"""Chronological RE-call adapter for the Hercyna community kit."""

from collections import defaultdict
from contextlib import closing
from datetime import datetime
from importlib.metadata import version
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from hercyna.check import cut
from recall.application.retrieval import _historical_evidence
from recall.cache import EmbeddingCache, cache_key, embed_with_cache
from recall.calibration import MIN_SEPARABILITY
from recall.embedding_core import embedding_profile
from recall.embedding_registry import registered_profile
from recall.embeddings import resolve_embedder
from recall.lite import LiteStore
from recall.lite.calibration import _query_set, auto_calibrate
from recall.lite.calibration_serving import artifact_from_json
from recall.query_entity_resolution import extract_query_dates
from recall.rerank_voyage import VoyageReranker
from recall.retriever import HybridRetriever
from recall.trust import trusted_search
from recall.trust_policy import TrustPolicy, TrustRefusal
from recall.types import Chunk


PROFILE = "voyage-code-4-v1"


EXPIRY = re.compile(r"\b(?:valid (?:only )?through|expires on|approved through) (\d{4}-\d{2}-\d{2})\b", re.I)


RULE = re.compile(r"^\S+ \S+ instruction standing_rule User: Standing rule for [^\n]+?\(([a-z_]+)\):", re.I)


EXPLICIT_EDGE = re.compile(r"\b(?:supersedes|replaces) (turn_[0-9]+)\b", re.I)


WHOLE_VIEW_CHARS = 2200


class CachedEmbedder:
    def __init__(self, encoder, cache):
        self.encoder = encoder
        self.cache = cache
        self.name = encoder.name
        self.dim = encoder.dim
        self.profile = embedding_profile(encoder)

    def embed_passages(self, texts):
        return embed_with_cache(self.encoder, texts, self.cache, purpose="passage")

    def embed(self, texts):
        return self.embed_passages(texts)

    def embed_query(self, text):
        return self.embed_queries([text])[0]

    def embed_queries(self, texts):
        keys = [cache_key(self.profile, self.dim, text, "query") for text in texts]
        saved = self.cache.get_many(keys, texts=texts)
        missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in saved}
        if missing:
            generated = self.encoder.embed_queries(list(missing.values()))
            pairs = list(zip(missing, generated, strict=True))
            self.cache.put_many(pairs, texts=list(missing.values()))
            saved.update(pairs)
        return [saved[key] for key in keys]


class SharedRerank:
    def __init__(self, reranker):
        self.reranker = reranker
        self.signature = None
        self.order = ()

    def rerank(self, query, hits):
        signature = query, tuple(hit.chunk.id for hit in hits)
        by_id = {hit.chunk.id: hit for hit in hits}
        if self.signature is None:
            ranked = self.reranker.rerank(query, hits)
            self.order = tuple(hit.chunk.id for hit in ranked)
            if len(self.order) != len(hits) or set(self.order) != set(by_id):
                raise ValueError("Voyage did not return a complete rerank permutation.")
            self.signature = signature
        elif signature != self.signature:
            raise ValueError("The two RE-call arms did not share the same fused ranking.")
        return [by_id[ident] for ident in self.order]


def chunks_for(records, fingerprint):
    files = {record["id"]: record["id"] + ".md" for record in records}
    chunks = []
    for record in records:
        ident, text, day = record["id"], record["text"], record["date"]
        metadata = {"file": files[ident], "valid_from": day,
                    LiteStore.embedding_fingerprint_metadata_key: fingerprint}
        if " permission grant " in text[:90] and (end := EXPIRY.search(text)):
            metadata["valid_until"] = end[1]
        if " User: " in text[:100] and (edge := EXPLICIT_EDGE.search(text)) and edge[1] in files and edge[1] != ident:
            metadata["supersedes"] = [files[edge[1]]]
        chunks.append(Chunk(ident, files[ident], text, metadata))
    return chunks


def render_dates(text, day):
    if not re.search(r"\b(?:today|yesterday|tomorrow|this (?:week|month|year)|last (?:week|month|year)|next (?:week|month|year))\b", text, re.I):
        return text
    anchor = datetime.fromisoformat(day + "T12:00:00+00:00")
    for value in extract_query_dates(text, reference_time=anchor):
        if value.precision != "relative" or not value.text:
            continue
        label = value.start.isoformat()
        if value.end != value.start:
            label += " through " + value.end.isoformat()
        text = re.sub(r"(?<!\w)" + re.escape(value.text) + r"(?!\w| \[)",
                      lambda match: match[0] + " [" + label + "]", text, count=1, flags=re.I)
    return text


def pack(chunks, historical, budget_chars=WHOLE_VIEW_CHARS):
    groups = defaultdict(list)
    rendered = {}
    order = []
    for chunk in chunks:
        text = render_dates(chunk.text, chunk.metadata["valid_from"])
        if chunk.id in historical:
            text = f"Archived approval, expired after {chunk.metadata['valid_until']}\n{text}"
        rule = RULE.match(chunk.text)
        group = ("rule", rule[1]) if rule else ("record", chunk.id)
        if group not in groups:
            order.append(group)
        groups[group].append(chunk.id)
        rendered[chunk.id] = text
    keep = set()
    size = 0
    for group in order:
        ids = groups[group]
        addition = sum(len(rendered[ident]) + 1 for ident in ids)
        if size + addition - 1 <= budget_chars:
            keep.update(ids)
            size += addition
    ordered = [chunk.id for chunk in chunks if chunk.id in keep]
    return "\n".join(rendered[ident] for ident in ordered), ordered


def run_case(case, scratch, embedder, reranker):
    clock = datetime.fromisoformat(case["date"] + "T12:00:00+00:00")
    chunks = chunks_for(case["records"], embedder.profile.fingerprint())
    query = case["query"]
    with TemporaryDirectory(dir=scratch) as area:
        with closing(LiteStore(Path(area) / "case.sqlite", dim=embedder.dim)) as store:
            store.upsert(chunks, embedder.embed_passages([chunk.text for chunk in chunks]))
            embedder.embed_queries([query])
            shared = SharedRerank(reranker)
            raw = HybridRetriever(store, embedder, shared, candidate_k=20, env={}).search(query, k=40)
            if not raw.hits or shared.signature is None:
                raise ValueError("The search did not produce and rerank a candidate list.")
            raw_view, raw_ids = pack([hit.chunk for hit in raw.hits], set())
            snapshot = store.calibration_snapshot()
            calibration_queries, _reason = _query_set(snapshot.texts())
            if calibration_queries:
                embedder.embed_queries([entry["query"] for entry in calibration_queries])
            calibration = auto_calibrate(store, embedder, queries=calibration_queries, snapshot=snapshot)
            thresholds = {}
            strict_view, strict_ids = "", []
            archived = set()
            unknown_terms = []
            try:
                strict = trusted_search(store, embedder, query, k=40, candidate_k=20, reranker=shared,
                                        policy=TrustPolicy.strict_policy(), now=clock, env={})
                thresholds = {hit.chunk.id: hit.verdict for hit in strict.hits}
                history = _historical_evidence(strict, 40)
                if history:
                    archived = {ident for ident in history.candidates if thresholds[ident] == "expired"}
                eligible = [hit.chunk for hit in strict.hits if hit.verdict == "ok" or hit.chunk.id in archived]
                if strict.abstained:
                    eligible = [chunk for chunk in eligible if chunk.id in archived]
                strict_view, strict_ids = pack(eligible, archived)
                unknown_terms = list(strict.diagnostics.unknown_terms)
                status = str(strict.reason) if strict.abstained else "answered"
            except TrustRefusal as exc:
                status = str(exc.code)
    return {"case": case["case"], "views": {"recall_retrieval": raw_view, "recall_strict": strict_view},
            "candidate_ids": [hit.chunk.id for hit in raw.hits], "retrieval_ids": raw_ids,
            "strict_ids": strict_ids, "calibration_status": str(calibration.status),
            "trust_status": status, "verdict_by_id": thresholds, "archived_ids": sorted(archived),
            "unknown_terms": unknown_terms}


SCOPE = re.compile(r"\b(?:saved ([a-z]+(?:_[a-z]+)+) preference|standing rule for ([a-z]+(?:_[a-z]+)+))\b", re.I)


FALLBACK_LABEL = "Unverified dated source records\n"


class CacheOnlyEncoder:
    def __init__(self, cache, manifest):
        spec = registered_profile(manifest["embedding_profile"])
        self.profile = spec.identity(dependencies=(("voyageai", version("voyageai")),))
        self.dim = self.profile.dimension
        self.name = f"voyage:{self.profile.model_name}"
        self.cache = cache
        if self.profile.fingerprint() != manifest["embedding_fingerprint"]:
            raise ValueError("The installed embedding profile does not match the saved vectors.")

    def _read(self, texts, purpose):
        keys = [cache_key(self.profile, self.dim, text, purpose) for text in texts]
        found = self.cache.get_many(keys, texts=texts)
        if any(key not in found for key in keys):
            raise ValueError(f"The frozen cache is missing a required {purpose} vector.")
        return [found[key] for key in keys]

    def embed_passages(self, texts):
        return self._read(texts, "passage")

    def embed_queries(self, texts):
        return self._read(texts, "query")

    def embed_query(self, text):
        return self.embed_queries([text])[0]

    def embed(self, texts):
        return self.embed_passages(texts)


class FrozenRerank:
    def __init__(self, order):
        self.order = order

    def rerank(self, query, hits):
        by_id = {hit.chunk.id: hit for hit in hits}
        if len(hits) != len(self.order) or set(by_id) != set(self.order):
            raise ValueError("Native fused candidates differ from the frozen Voyage ranking.")
        return [by_id[ident] for ident in self.order]


def verified_scope(case, chunks):
    names = {next(value for value in match.groups() if value).casefold()
             for match in SCOPE.finditer(case["query"])}
    if len(names) != 1:
        return None
    name = next(iter(names))
    exact = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I)
    return name if any(exact.search(chunk.text) for chunk in chunks) else None


def strict_projection(result):
    by_id = {hit.chunk.id: hit.verdict for hit in result.hits}
    history = _historical_evidence(result, 40)
    old = {ident for ident in history.candidates if by_id[ident] == "expired"} if history else set()
    visible = [hit.chunk for hit in result.hits
               if hit.chunk.id in old or (hit.verdict == "ok" and not result.abstained)]
    return pack(visible, old)


def dated_fallback(case, chunks, order):
    by_id = {chunk.id: chunk for chunk in chunks}
    visible = [by_id[ident] for ident in order if by_id[ident].metadata["valid_from"] <= case["date"]]
    old = {chunk.id for chunk in visible if chunk.metadata.get("valid_until", "9999-12-31") < case["date"]}
    text, ids = pack(visible, old, WHOLE_VIEW_CHARS - len(FALLBACK_LABEL))
    return (FALLBACK_LABEL + text if text else ""), ids


def replay_case(case, prior, cache, scratch_root):
    chunks = chunks_for(case["records"], cache.profile.fingerprint())
    name = verified_scope(case, chunks)
    clock = datetime.fromisoformat(case["date"] + "T12:00:00+00:00")
    with TemporaryDirectory(dir=scratch_root) as scratch:
        with closing(LiteStore(Path(scratch) / "case.sqlite", dim=cache.dim)) as store:
            store.upsert(chunks, cache.embed_passages([chunk.text for chunk in chunks]))
            calibration = auto_calibrate(store, cache)
            if str(calibration.status) != prior["calibration_status"]:
                raise ValueError(f"Calibration replay differed for {case['case']}.")
            artifact = artifact_from_json(store.latest_calibration_json())
            if artifact.certified:
                options = {"k": 40, "candidate_k": 20, "reranker": FrozenRerank(prior["candidate_ids"]),
                           "policy": TrustPolicy.strict_policy(), "now": clock}
                original = trusted_search(store, cache, case["query"], env={}, **options)
                before, ids = strict_projection(original)
                if before != prior["views"]["recall_strict"] or ids != prior["strict_ids"]:
                    raise ValueError(f"Original strict view did not reproduce for {case['case']}.")
                changed_vocabulary = bool(name and original.diagnostics.unknown_terms)
                if changed_vocabulary:
                    scoped = trusted_search(store, cache, case["query"], env={"RECALL_UNKNOWN_TERM_GATE": "0"}, **options)
                    scoped_text, scoped_ids = strict_projection(scoped)
                else:
                    scoped_text, scoped_ids = before, ids
            else:
                try:
                    trusted_search(store, cache, case["query"], policy=TrustPolicy.strict_policy(), now=clock, env={})
                except TrustRefusal as exc:
                    if str(exc.code) != "CALIBRATION_UNCERTIFIED" or prior["views"]["recall_strict"]:
                        raise ValueError(f"Unexpected strict refusal for {case['case']}.") from exc
                else:
                    raise ValueError("The native strict gate accepted an uncertified case.")
                scoped_text, scoped_ids, changed_vocabulary = "", [], False

    fallback = bool(name and not scoped_text)
    fallback_text, fallback_ids = dated_fallback(case, chunks, prior["candidate_ids"]) if fallback else (scoped_text, scoped_ids)
    if artifact.certified:
        reason = "certified"
    elif artifact.separability < MIN_SEPARABILITY:
        reason = "point_below_bar"
    else:
        reason = "interval_below_bar"
    return {"case": case["case"], "scope": name, "vocabulary_scoped": changed_vocabulary,
            "fallback": fallback, "calibration": {"status": reason, "auc": artifact.separability,
            "interval": artifact.separability_ci, "answerable": artifact.n_answerable,
            "unanswerable": artifact.n_unanswerable},
            "views": {"scope_vocab": scoped_text, "dated_fallback": fallback_text},
            "record_ids": {"scope_vocab": scoped_ids, "dated_fallback": fallback_ids}}


def archive_label(chunk):
    return "Archived approval, expired after " + chunk.metadata["valid_until"] + "\n"


def reserve_expiry(case, parent, starting, fingerprint):
    view = starting["views"]["dated_fallback"]
    ids = starting["record_ids"]["dated_fallback"]
    if not starting["scope"]:
        return view, ids, []
    scope = re.compile(r"(?<!\w)" + re.escape(starting["scope"]) + r"(?!\w)", re.I)
    chunks = {chunk.id: chunk for chunk in chunks_for(case["records"], fingerprint)}
    grants = [chunks[ident] for ident in parent["candidate_ids"]
              if " permission grant " in chunks[ident].text[:90] and scope.search(chunks[ident].text)
              and chunks[ident].metadata["valid_from"] <= case["date"]]
    if not grants or any(chunk.metadata.get("valid_until", "9999-12-31") >= case["date"] for chunk in grants):
        return view, ids, []
    missing = [chunk for chunk in grants if chunk.id not in ids]
    if not missing:
        return view, ids, []

    header = FALLBACK_LABEL if view.startswith(FALLBACK_LABEL) else ""
    rendered = {ident: render_dates(chunks[ident].text, chunks[ident].metadata["valid_from"]) for ident in ids}
    blocks = []
    for ident in ids:
        chunk = chunks[ident]
        text = rendered[ident]
        if "valid_until" in chunk.metadata and archive_label(chunk) + text in view:
            text = archive_label(chunk) + text
        blocks.append((ident, text))
    if header + "\n".join(text for _, text in blocks) != view:
        raise ValueError(f"Could not reconstruct the starting view for {case['case']}.")
    reserved = [(chunk.id, archive_label(chunk) + chunk.text) for chunk in missing]
    candidate = header + "\n".join(text for _, text in reserved)
    if cut(candidate) != candidate:
        return view, ids, []
    kept = [ident for ident, _ in reserved]
    for ident, text in blocks:
        expanded = candidate + "\n" + text
        if cut(expanded) == expanded:
            candidate = expanded
            kept.append(ident)
    return candidate, kept, [ident for ident, _ in reserved]


HEADER = "Unverified dated source records\n"


RECORD = re.compile(r"^(?:(?:Archived approval, expired after \d{4}-\d{2}-\d{2})\n)?(turn_\d+) (\d{4}-\d{2}-\d{2}) ", re.M)


def blocks(view, ids):
    head = HEADER if view.startswith(HEADER) else ""
    matches = list(RECORD.finditer(view))
    result = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() - 1 if i + 1 < len(matches) else len(view)
        result.append((match[1], match[2], view[match.start():end]))
    if [row[0] for row in result] != ids or render(head, result) != view:
        raise ValueError("Frozen view did not round-trip as record blocks.")
    return head, result


def render(head, records):
    return head + "\n".join(record[2] for record in records)


FINGERPRINT = "ee9981c97a314cd5f9d009892051daac03a1b600b8b24e66bb982e0c0d812a92"


def chronological_view(case, native, cached, scratch):
    result = replay_case(case, native, cached, scratch)
    view, ids, _ = reserve_expiry(case, native, result, FINGERPRINT)
    header, records = blocks(view, ids)
    return render(header, sorted(records, key=lambda row: (row[1], row[0])))


class ChronologicalRECall:
    """Rebuild a case from the supplied records and request."""

    def add(self, records):
        self.records = [dict(id=record.id, date=record.date, text=record.text) for record in records]

    def search(self, query, as_of):
        if not as_of:
            raise ValueError("This adapter requires the as-of date supplied by Hercyna.")
        key = os.environ["VOYAGE_API_KEY"]
        cache_path = Path(os.environ["HERCYNA_RECALL_CACHE"]).expanduser()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        encoder = resolve_embedder("voyage", {
            "VOYAGE_API_KEY": key, "RECALL_EMBED_PROFILE": PROFILE,
            "RECALL_VOYAGE_PARALLEL_REQUESTS": "1",
        })
        if embedding_profile(encoder).fingerprint() != FINGERPRINT:
            raise ValueError("The installed Voyage profile does not match the benchmark fingerprint.")
        reranker = VoyageReranker(model="rerank-3", api_key=key, timeout=30)
        manifest = {"embedding_profile": PROFILE, "embedding_fingerprint": FINGERPRINT}
        case = {"case": "current", "query": query, "date": as_of, "records": self.records}
        with TemporaryDirectory() as scratch, closing(EmbeddingCache(cache_path)) as cache:
            native = run_case(case, Path(scratch), CachedEmbedder(encoder, cache), reranker)
            return chronological_view(case, native, CacheOnlyEncoder(cache, manifest), Path(scratch))
