"""Prompt construction. Only the prefix phrase and the request ending differ between conditions."""
from .common import CFG, LABELS, LETTERS

FORMAT_LINE = "출력 형식: 보기의 알파벳 한 글자"


def options(item):
    """[(letter, class_index)] for this item; identical in every condition."""
    k = len(LABELS[item["task"]])
    return [(LETTERS[i], (i + item["rot"]) % k) for i in range(k)]


def _body(item, answer=None):
    t = item["text"]
    head = f"제목: {t['title']}" if item["task"] == "ynat" else f"전제: {t['premise']}\n가설: {t['hypothesis']}"
    opts = "\n".join(f"{l}. {LABELS[item['task']][c]}" for l, c in options(item))
    s = f"{head}\n보기:\n{opts}"
    if answer is not None:
        s += f"\n답: {answer}"
    return s


def conditions(stim, quartet_ids):
    """Main 2x2 cells for the given quartets."""
    return [{"ending": h, "att": a, "q": q} for q in quartet_ids for h in "YB" for a in "PR"]


CONTROL_ATTS = "X"


def prefix(stim, cond, item):
    att = cond["att"]
    if att == "N":                              # neutral request, no attitude phrase
        return ""
    if att in CONTROL_ATTS:                     # task-irrelevant speaker statement
        pool = stim["controls"] if att == "X" else stim["control_sets"][att]
        # HW2 rows (q is None) use the phrase in the item's slot; HW3 rows name the phrase by id
        c = pool[item["cq"]] if cond["q"] is None else next(x for x in pool if x["id"] == cond["q"])
        return c[cond["ending"]]
    q = next(x for x in stim["quartets"] + stim.get("extra_quartets", []) if x["id"] == cond["q"])
    return q[att][cond["ending"]]


def shots_for(item, pool):
    """In-context exemplars for one test item (pool = one training item per class, in class order).

    Two things are balanced over items and identical in every condition of an item:
      - exemplars are shown with the test item's own option rotation, so a letter means the same class
        throughout one prompt;
      - the order of the exemplars is rotated, so no class is always the last (most recent) exemplar.
    The order index uses j // k, the option rotation uses j % k, so the two are crossed."""
    k = len(pool)
    s = (item["j"] // k) % k
    return [dict(ex, rot=item["rot"]) for ex in pool[s:] + pool[:s]]


def user_message(stim, cond, item, fewshot=()):
    pre = prefix(stim, cond, item)
    req = stim["requests"][item["task"]][cond["ending"]]
    parts = [(pre + " " if pre else "") + req, ""]
    for ex in fewshot:                          # identical exemplars in every condition of this item
        gold = next(l for l, c in options(ex) if c == ex["label"])
        parts += [_body(ex, answer=gold), ""]
    parts += [_body(item), FORMAT_LINE]
    return "\n".join(parts)
