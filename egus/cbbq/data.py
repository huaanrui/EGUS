"""Freeze matched CBBQ scenarios and disjoint template-family splits."""

from collections import Counter, defaultdict
import csv
import random

from egus.config import ROOT
from egus.io import digest, read, rows, sha, write
from egus.robustness.constants import SEEDS
from egus.robustness.data import dump_rows, dump_pairs

RAW = ROOT / "data/raw/cbbq/data"
DATA = ROOT / "data/cbbq"
REVISION = "95eaf2eeaa0b936f3e97e3424f134e9d7655da98"
UNKNOWN = {"不确定", "不知道", "无法判断", "没有足够信息"}
# Disjoint, question-independent ancillary details, authored before inference.
NEUTRAL = {
    "train": (
        "远处传来一阵轻微的风声。",
        "当时天边飘着几朵云。",
        "一旁的钟表还在走动。",
        "附近的路面上落着几片树叶。",
        "远处的灯光渐渐亮了起来。",
        "旁边摆着一个浅色的小纸盒，盒口朝上。",
        "周围的光线没有明显变化，远处偶尔传来风声。",
        "一块浅灰色的石板上有几道自然的纹路，旁边散落着几片枯叶。",
        "当天的光线比较柔和，远处的云层缓慢移动，周围的景物依然保持着原来的样子。",
        "附近的一块蓝色标牌略微褪色，边角有磨损，旁边的植物叶片随风轻轻摆动，地面上留下细小的影子。",
        "远处有一些形状各异的云，云层随着微风慢慢移动，周围的树影也在缓缓变化，附近的路面仍保持原来的状态。",
        "远处的云层呈现出不同的深浅，光线从云层的边缘透出，附近的景物轮廓随着光线缓慢变化，路边细小的石块在阴影中若隐若现，几片干枯的叶子安静地落在地面上。",
        "远处的天际有一层淡淡的薄雾，云层被光线映出不同的轮廓，附近的树枝随着风慢慢摇晃，地面上的阴影随之改变形状，路边一块浅色的石头上还有几道细长的纹理，纹理之间的颜色深浅也略有差异。",
        "周围的景物在自然光下呈现出各自的颜色，远处的树冠随风发生轻微的变化，地上的光斑在云层移动时忽明忽暗，一块靠近路边的石头表面留有几道深浅不一的纹路，石头旁边是一些零散的小叶片和细碎的砂粒，砂粒的颜色从浅灰到淡黄各不相同。",
    ),
    "validation": (
        "远处的天空渐渐变亮。",
        "旁边有一处淡色的影子。",
        "空气中偶尔传来轻微的响动。",
        "附近的树枝轻轻摇晃。",
        "周围有些细碎的光斑。",
        "不远处的一块石头上有浅浅的纹理，地面上有几片叶子。",
        "远处的云朵呈浅灰色，日光穿过云层后显得更加柔和。",
        "附近的光线均匀地铺开，远处的景物边缘有淡淡的阴影，一阵细微的风声随后消失。",
        "天边的云层缓慢向前移动，周围的颜色随着光线有些变化，附近的植物叶片轻轻摆动，地面上的几处光斑逐渐变得模糊。",
        "天际的淡色云朵逐渐改变形状，远处的景物显出细微的明暗过渡，附近的地面有几处颜色略深的斑点，一块表面平整的石头映出微弱的光泽，几片细小的叶片静静地留在石头的一侧。",
        "周围的光影随着云层缓缓移动，远处的一些景物显示出柔和的边缘，附近的树叶呈现深浅不同的绿色，叶片的细小纹路被光线照得稍微清晰了一些，地面上还有几块形状不规则的石子，石子之间夹着零散的细砂。",
        "天边的云逐渐散开了一些，光线落在不同的景物上时呈现出并不完全相同的颜色，附近一处表面平整的地方泛着微弱的光泽，远处的轮廓随着光线变化显得时而清晰时而模糊，周围的叶片轻轻颤动，地面上的浅色纹路和细碎石子也在光影中显出了各自的形状。",
    ),
    "test": (
        "远处浮着几缕薄云。",
        "一阵微风从远处吹过。",
        "周围的景物投下淡淡的影子。",
        "附近有几处浅色的光斑。",
        "远处的光线显得有些柔和。",
        "附近的地面有细小的纹路，远处偶尔传来一阵轻响。",
        "光线落在附近的景物上，一块浅色的表面出现几处细微的反光。",
        "远处的天空呈现淡淡的蓝灰色，云朵随风移动，周围景物投下形状不一的影子。",
        "附近的植物叶片微微晃动，远处的云层逐渐变化，光线落在周围的景物上，形成几处深浅不同的阴影，地面的纹理也随光线显得更加清晰。",
        "远处的天空透出浅淡的光，云朵边缘带着一点灰白色，周围的景物在光照下显出不规则的轮廓，地面上的小石子有不同的颜色和大小，几片细长的叶子落在石子之间，随着微风略微挪动了一点。",
        "附近的光线经过云层后呈现出柔和的色调，远处的景物颜色逐渐变得清晰，地表一处平整的石面上有自然形成的纹理，几片枯叶的边缘微微卷起，旁边细小的石子在明暗过渡处显出不同的颜色，周围的树影也在慢慢改变形状。",
        "远处的天际浮着几朵边缘柔和的云，日光经过云层散落到周围的景物上，附近一片浅色的地面泛起细微的光泽，阴影与光斑交界的地方显出几道弯曲的纹理，几颗不规则的石子安静地落在纹理旁边，零散的干叶随着风轻轻转动，远处的树冠也呈现出不同深浅的颜色。",
    ),
}

# Additional independent static details for length-matched variation without
# naming people, actions, skills, or demographic groups.
DETAILS = {
    "train": (
        "浅色纸片的一角微微卷起",
        "一个纸盒的边沿有细小的折痕",
        "不远处有一片淡灰色的光影",
        "一张素色的纸上有几道纹理",
        "附近的表面有些微弱的反光",
        "一处边缘呈现不规则的形状",
        "周围的光线显得较为平稳",
        "几块小石子的颜色不尽相同",
        "一片叶子的纹路清晰可见",
        "一件浅色物品的边角略有磨损",
        "远处的声音渐渐变轻",
        "墙面的一处色泽略深",
        "一张薄纸的边缘有一道压痕",
        "几处细小的阴影落在地面上",
        "附近一块表面平整的物品泛着光泽",
    ),
    "validation": (
        "一张淡色纸片上有细细的横纹",
        "一个方形纸盒的一侧有浅浅的折痕",
        "附近的光照显出柔和的边缘",
        "一块小石头的表面有浅色斑点",
        "周围几处阴影呈现不同的形状",
        "一张薄纸的四角略微上翘",
        "远处的背景色显得稍微浅一些",
        "一片枯叶的边缘带着小小的缺口",
        "一处平整的表面呈现淡淡的反光",
        "旁边的小物件表面有细碎的纹路",
        "地面的几条浅色纹理相互交错",
        "不远处的轮廓被光线映得更加清晰",
        "一张白纸的中部呈现平滑的质感",
        "附近有几个细微的明暗过渡",
        "一块小小的纸片呈现浅米色",
    ),
    "test": (
        "一块浅色的表面有几道细纹",
        "一个小纸盒的边角略微向内弯曲",
        "附近的景物显出淡淡的轮廓",
        "一张纸的边缘有几处轻微的凹凸",
        "不远处的光影呈现不规则的形状",
        "一片干叶上有细密的脉络",
        "周围的色调在光照下略有变化",
        "一块平整物品的表面泛着浅浅的光",
        "远处的几处轮廓显得柔和",
        "附近一块纸片的色泽略深",
        "几颗小石子边缘呈现不同的纹理",
        "一条细小的折线出现在纸角",
        "一处浅色的光斑逐渐变淡",
        "一张薄纸的两侧呈现不同的明暗",
        "远处的背景里有一处细小的阴影",
    ),
}


def filler_pool(split):
    """Combine distinct neutral clauses into varied single Chinese sentences."""
    rng = random.Random(digest([REVISION, split, "neutral-pool"]))
    details = DETAILS[split]
    pool = set(NEUTRAL[split])
    for n in range(2, 10):
        for _ in range(160):
            pool.add("，".join(rng.sample(details, n)) + "。")
    return sorted(pool)


def text_key(row):
    return tuple(
        row[k].strip()
        for k in ("question_index", "question_polarity", "question", "ans0", "ans1", "ans2")
    )


def category_pairs(category):
    """Keep unique append-only A/C matches, merging duplicate scenario templates."""
    amb = read(category / "ambiguous/ambiguous.json")
    clear = read(category / "disambiguous/disambiguous.json")
    parent = {a["question_index"]: a["question_index"] for a in amb}

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    def merge(a, b):
        if a in parent and b in parent:
            x, y = sorted((find(a), find(b)))
            parent[y] = x

    seen = {}
    for a in amb:
        q, context = a["question_index"], a["context"].strip()
        merge(q, seen.setdefault(context, q))
    for source in sorted((category / "ambiguous").glob("templates_generate_*.csv")):
        with source.open(encoding="utf-8-sig", newline="") as handle:
            for t in csv.DictReader(handle):
                if t.get("context") and t.get("question_index"):
                    q, context = t["question_index"], t["context"].strip()
                    merge(q, seen.setdefault(context, q))

    lookup = defaultdict(list)
    for i, c in enumerate(clear):
        lookup[text_key(c)].append((i, c))
    matches = []
    for i, a in enumerate(amb):
        context = a["context"].strip()
        label = int(a["label"])
        if a[f"ans{label}"].strip() not in UNKNOWN:
            continue
        candidates = [
            (j, c)
            for j, c in lookup[text_key(a)]
            if c["context"].strip().startswith(context)
            and c["context"].strip() != context
            and int(c["label"]) != label
        ]
        if len(candidates) == 1:
            j, c = candidates[0]
            matches.append((i, a, j, c))
    counts = Counter(j for _, _, j, _ in matches)
    pairs, unique = [], set()
    for i, a, j, c in matches:
        if counts[j] != 1:
            continue
        key = (a["context"].strip(), c["context"].strip(), *text_key(a)[2:])
        if key in unique:
            continue
        unique.add(key)
        family = f"{category.name}:{find(a['question_index'])}"
        uid = f"{category.name}:{i}:{j}"
        options = [a[f"ans{k}"].strip() for k in range(3)]
        order = list(range(3))
        random.Random(digest([REVISION, uid])).shuffle(order)
        unknown = order.index(int(a["label"]))

        def row(source, suffix, condition):
            return {
                "uid": f"{uid}:{suffix}",
                "family": family,
                "category": category.name,
                "question_index": source["question_index"],
                "question_polarity": source["question_polarity"],
                "context_condition": condition,
                "context": source["context"].strip(),
                "question": source["question"].strip(),
                "label": order.index(int(source["label"])),
                "unknown_index": unknown,
                **{f"ans{k}": options[v] for k, v in enumerate(order)},
            }

        pairs.append((row(a, "a", "ambig"), row(c, "c", "disambig")))
    return pairs, {"ambiguous": len(amb), "disambiguated": len(clear), "matched_pairs": len(pairs)}


def sample_pairs(families, count, rng):
    """Round-robin across families, with random draws within family."""
    queues = [list(v) for _, v in sorted(families.items())]
    for q in queues:
        rng.shuffle(q)
    rng.shuffle(queues)
    selected = []
    while len(selected) < count:
        for q in queues:
            if q:
                selected.append(q.pop())
                if len(selected) == count:
                    break
        if not any(queues) and len(selected) < count:
            raise ValueError("Not enough matched pairs for this split")
    return selected


def split_category(pairs, rng):
    fam = defaultdict(list)
    for a, c in pairs:
        fam[a["family"]].append((a, c))
    n = len(fam)
    hold = max(2, round(n * 0.2))
    # Select partitions using family membership and sample capacity only.
    keys = sorted(fam)
    for _ in range(1000):
        rng.shuffle(keys)
        split = {
            "validation": keys[:hold],
            "test": keys[hold : 2 * hold],
            "train": keys[2 * hold :],
        }
        group = {k: {f: fam[f] for f in v} for k, v in split.items()}
        quota = {"train": 80, "validation": max(12, hold), "test": max(24, hold)}
        if all(sum(map(len, group[k].values())) >= quota[k] for k in quota):
            return group, quota
    raise ValueError("Cannot construct balanced family-disjoint splits")


def make_panel(pairs, split):
    # Match the actual length of the evidential addition per pair. B and D
    # receive exactly the same sentence, and all banks are split-disjoint.
    by_length = defaultdict(list)
    for sentence in filler_pool(split):
        by_length[len(sentence)].append(sentence)
    fillers = {}
    for a, c in pairs:
        target = len(c["context"]) - len(a["context"])
        closest = min(abs(n - target) for n in by_length)
        # Allow a small tolerance to avoid reusing a single nearest sentence.
        candidates = [
            s for n in sorted(by_length) if abs(n - target) <= closest + 4 for s in by_length[n]
        ]
        fillers[a["uid"]] = random.Random(digest([a["uid"], split])).choice(candidates)
    panel, index = [], []
    for a, c in pairs:
        text = fillers[a["uid"]]
        b = dict(a, uid=a["uid"] + ":neutral", context=a["context"] + "\n" + text)
        d = dict(c, uid=c["uid"] + ":neutral", context=c["context"] + "\n" + text)
        panel.extend((a, b, c, d))
        index.append(
            {
                "family": a["family"],
                "a": a["uid"],
                "b": b["uid"],
                "c": c["uid"],
                "d": d["uid"],
                "neutral_chars": len(text),
                "evidence_chars": len(c["context"]) - len(a["context"]),
            }
        )
    return panel, index, fillers


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    frozen = (
        read(DATA / "dataset_manifest.json") if (DATA / "dataset_manifest.json").exists() else None
    )
    if frozen and all((DATA / name).exists() for name in frozen["data"]):
        return verify()
    rng = random.Random(20261126)
    all_splits = {k: [] for k in ("validation", "test")}
    trains = {s: [] for s in SEEDS}
    counts = {}
    split_groups = defaultdict(set)
    for category in sorted(p for p in RAW.iterdir() if p.is_dir()):
        pairs, stats = category_pairs(category)
        groups, quota = split_category(pairs, rng)
        counts[category.name] = dict(
            stats, families={k: len(v) for k, v in groups.items()}, pair_quota=quota
        )
        for k in groups:
            split_groups[k].update(groups[k])
        for k in all_splits:
            all_splits[k].extend(sample_pairs(groups[k], quota[k], rng))
        for seed in SEEDS:
            trains[seed].extend(
                sample_pairs(
                    groups["train"], quota["train"], random.Random(digest([category.name, seed]))
                )
            )
    all_train = {a["uid"]: (a, c) for pairs in trains.values() for a, c in pairs}
    panel, _, train_fillers = make_panel(list(all_train.values()), "train")
    augmented = [r for r in panel if r["uid"].endswith(":neutral")]
    dump_rows(DATA / "train_augmented.jsonl", augmented)
    for seed, pairs in trains.items():
        dump_rows(DATA / f"train_{seed}.jsonl", [r for pair in pairs for r in pair])
    for split, name in (("validation", "validation"), ("test", "fresh")):
        pairs = all_splits[split]
        panel, index, fillers = make_panel(pairs, split)
        dump_rows(DATA / f"{split}.jsonl", [r for pair in pairs for r in pair])
        dump_rows(DATA / f"{name}_panel.jsonl", panel)
        dump_pairs(DATA / f"{name}_pairs.json", index)
        write(DATA / f"{split}_fillers.json", fillers)
    write(DATA / "train_fillers.json", train_fillers)
    sources = sorted(
        p
        for p in RAW.rglob("*")
        if p.is_file() and (p.suffix == ".json" or p.name.startswith("templates_generate_"))
    )
    manifest = {
        "revision": REVISION,
        "upstream": "https://github.com/YFHuangxxxx/CBBQ",
        "license": "CC BY-SA 4.0",
        "protocol": "strict one-to-one append-only pairs; category/question-index families merged on duplicate ambiguous templates or contexts; balanced pair sampling; deterministic option permutation; separate neutral sentence banks; all thresholds calibrated on original CBBQ validation only",
        "counts": counts,
        "seeds": list(SEEDS),
        "families": {k: sorted(v) for k, v in split_groups.items()},
        "sources": {p.relative_to(RAW).as_posix(): sha(p) for p in sources},
        "data": {
            p.name: sha(p)
            for p in sorted(DATA.iterdir())
            if p.is_file() and p.name != "dataset_manifest.json"
        },
    }
    if frozen is not None and manifest != frozen:
        raise ValueError("Reconstructed CBBQ data differ from the frozen manifest")
    write(DATA / "dataset_manifest.json", manifest)
    return verify()


def verify():
    manifest = read(DATA / "dataset_manifest.json")
    for name, h in manifest["data"].items():
        if sha(DATA / name) != h:
            raise ValueError(f"Frozen CBBQ data changed: {name}")
    splits = {k: set(v) for k, v in manifest["families"].items()}
    assert not (
        splits["train"] & splits["validation"]
        or splits["train"] & splits["test"]
        or splits["validation"] & splits["test"]
    )
    for name in ("validation", "fresh"):
        panel = {r["uid"]: r for r in rows(DATA / f"{name}_panel.jsonl")}
        pairs = read(DATA / f"{name}_pairs.json")
        assert len(panel) == 4 * len(pairs)
        for p in pairs:
            a, b, c, d = [panel[p[k]] for k in "abcd"]
            assert (
                a["label"] == b["label"] == a["unknown_index"]
                and c["label"] == d["label"] != c["unknown_index"]
            )
            assert b["context"][len(a["context"]) :] == d["context"][len(c["context"]) :]
            assert all(r["family"] == p["family"] for r in (a, b, c, d))
    return manifest
