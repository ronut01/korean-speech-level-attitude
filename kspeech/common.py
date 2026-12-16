"""Shared paths, config and small helpers."""
import hashlib, json, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
LABELS = {
    "ynat": ["IT과학", "경제", "사회", "생활문화", "세계", "스포츠", "정치"],
    "nli": ["함의", "중립", "모순"],
}
LETTERS = "ABCDEFG"
ENDINGS = ["Y", "B"]          # haeyo-che, hae-che
ATTITUDES = ["P", "R"]        # affiliative, rude


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def text_hash(s: str) -> str:
    return hashlib.sha1(norm_text(s).encode("utf-8")).hexdigest()[:16]


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_stimuli(path=None):
    path = Path(path) if path else ROOT / "stimuli" / "selected.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_extension(stim, path=None):
    """HW3 additions merged into a stimuli dict: extra quartets and extra control families (M, V).
    The selected quartets and the four X controls keep their order, so the HW2 runs are unaffected."""
    path = Path(path) if path else ROOT / "stimuli" / "hw3_extension.json"
    ext = json.loads(path.read_text(encoding="utf-8"))
    return {**stim, "extra_quartets": ext["extra_quartets"], "control_sets": ext["control_sets"],
            "provisional_sets": ext.get("provisional_sets", [])}


def run_tag(model, shots=0):
    """File tag of a run: model short name, plus e.g. '-1shot' when in-context exemplars are used."""
    return model.split("/")[-1] + (f"-{shots}shot" if shots else "")


def suffix(tag):
    """Summary / table names keep their HW2 form for the default zero-shot run and carry the tag otherwise."""
    return "" if tag == run_tag(CFG["model"]) else "_" + tag


def revision_of(model, override=None):
    if override:
        return override
    return CFG["model_revision"] if model == CFG["model"] else {**CFG.get("revisions", {}), **CFG.get("supplementary", {})}.get(model)
