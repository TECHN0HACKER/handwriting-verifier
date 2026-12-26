"""Build a complete metadata CSV from IAM word PNGs' embedded XML metadata."""
from __future__ import annotations
import argparse, csv, hashlib, os, random, re
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image, UnidentifiedImageError

WORD_RE = re.compile(r"^(.+)-(\d{2})-(\d{2})\.png$", re.I)
ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def parse_xml_from_image(path: Path):
    with Image.open(path) as im:
        raw = im.info.get("xml") or im.info.get("Description")
    if not raw:
        raise ValueError("No embedded XML/Description metadata")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    return ET.fromstring(raw)


def get_attr(element, *names, default=""):
    for name in names:
        if element.get(name) is not None:
            return element.get(name)
    return default


def build_index(image_root: Path, output_csv: Path, min_text_length: int = 1,
                exclude_seg_err: bool = False, max_width: int = 1000, seed: int = 42):
    form_dirs = sorted(p for p in image_root.glob("*/*") if p.is_dir())
    if not form_dirs:
        raise FileNotFoundError(f"No form directories like <root>/<prefix>/<form_id> under {image_root}")
    records, seen_bbox, form_info = [], set(), {}
    counters = defaultdict(int)
    for form_dir in form_dirs:
        pngs = sorted(form_dir.glob("*.png"))
        if not pngs:
            continue
        root = None
        for p in pngs:
            try:
                if p.stat().st_size == 0: continue
                root = parse_xml_from_image(p)
                break
            except (OSError, ValueError, ET.ParseError, UnidentifiedImageError):
                continue
        if root is None:
            counters["forms_without_xml"] += 1
            continue
        writer_id = get_attr(root, "writer-id", "writer_id")
        form_id = get_attr(root, "id", default=form_dir.name) or form_dir.name
        form_info[form_id] = writer_id
        if not writer_id or writer_id == "000":
            counters["excluded_writer_000_or_missing_forms"] += 1
            continue
        # Build a single word-id -> line metadata lookup; avoid repeatedly scanning the XML tree.
        line_by_word = {}
        for line_el in root.iter():
            if line_el.tag.split("}")[-1].lower() != "line":
                continue
            for child in line_el.iter():
                if child.tag.split("}")[-1].lower() == "word" and child.get("id"):
                    line_by_word[child.get("id")] = line_el
        for word in root.iter():
            if word.tag.split("}")[-1].lower() != "word":
                continue
            word_id = get_attr(word, "id")
            if not word_id:
                continue
            path = form_dir / f"{word_id}.png"
            if not path.exists() or path.stat().st_size == 0:
                counters["missing_or_zero_byte"] += 1; continue
            text = get_attr(word, "text", "transcription").strip()
            if not ALNUM_RE.search(text) or len(text) < min_text_length:
                counters["punctuation_or_short_text"] += 1; continue
            cmps = [c for c in word if c.tag.split("}")[-1].lower() == "cmp"]
            if not cmps:
                counters["no_components"] += 1; continue
            xs, ys, xe, ye = [], [], [], []
            for cmp_el in cmps:
                try:
                    x, y = int(cmp_el.get("x", "-1")), int(cmp_el.get("y", "-1"))
                    w, h = int(cmp_el.get("width", "-1")), int(cmp_el.get("height", "-1"))
                except ValueError:
                    continue
                if x < 0 or y < 0 or w <= 0 or h <= 0: continue
                xs.append(x); ys.append(y); xe.append(x+w); ye.append(y+h)
            if not xs:
                counters["invalid_bbox"] += 1; continue
            bbox_x, bbox_y = min(xs), min(ys)
            bbox_w, bbox_h = max(xe)-bbox_x, max(ye)-bbox_y
            if bbox_w <= 1 or bbox_h <= 1 or bbox_w > max_width:
                counters["empty_or_extreme_bbox"] += 1; continue
            line_id = "-".join(word_id.split("-")[:-1])
            # Deduplicate overlapping/error segments that refer to the same physical component box.
            key = (form_id, bbox_x, bbox_y, bbox_w, bbox_h)
            if key in seen_bbox:
                counters["duplicate_bbox"] += 1; continue
            seen_bbox.add(key)
            m = WORD_RE.match(path.name)
            if not m:
                counters["bad_word_id"] += 1; continue
            prefix = form_id.rsplit("-", 1)[0] if form_id[-1:].isalpha() else form_id
            prompt_id = re.sub(r"[a-z]$", "", form_id)
            line_el = line_by_word.get(word_id)
            seg_status = get_attr(line_el, "segmentation", "status", default="") if line_el is not None else ""
            threshold = get_attr(line_el, "threshold", "thresh", default="") if line_el is not None else ""
            if exclude_seg_err and seg_status.lower() == "err":
                counters["segmentation_error"] += 1; continue
            try:
                with Image.open(path) as im:
                    width, height = im.size
                    if im.mode != "L": im = im.convert("L")
                    if width <= 1 or height <= 1: raise ValueError("empty image")
            except (OSError, UnidentifiedImageError, ValueError):
                counters["unreadable_or_empty"] += 1; continue
            if width > max_width:
                counters["extreme_image_width"] += 1; continue
            records.append({"word_id": word_id, "image_path": str(path.resolve()), "writer_id": writer_id,
                            "form_id": form_id, "line_id": line_id, "prompt_id": prompt_id,
                            "transcription": text, "seg_status": seg_status, "line_threshold": threshold,
                            "bbox_x": bbox_x, "bbox_y": bbox_y, "bbox_w": bbox_w, "bbox_h": bbox_h,
                            "orig_width": width, "orig_height": height})
    if not records:
        raise RuntimeError("No usable records found; check --image-root and XML structure")
    # Deterministic writer-disjoint split, stratified by whether the writer has multiple forms.
    writer_forms = defaultdict(set)
    for r in records: writer_forms[r["writer_id"]].add(r["form_id"])
    groups = {"single": [], "multi": []}
    for w, forms in writer_forms.items(): groups["multi" if len(forms) >= 2 else "single"].append(w)
    rng = random.Random(seed); split_by_writer = {}
    for group in groups.values():
        rng.shuffle(group); n = len(group)
        n_train = round(.70*n); n_val = round(.15*n)
        for w in group[:n_train]: split_by_writer[w] = "train"
        for w in group[n_train:n_train+n_val]: split_by_writer[w] = "val"
        for w in group[n_train+n_val:]: split_by_writer[w] = "test"
    for r in records: r["split"] = split_by_writer[r["writer_id"]]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    print(f"Wrote {len(records):,} usable word records to {output_csv}")
    print(f"Writers: {len(writer_forms)} | split writers: " + ", ".join(f"{s}={sum(v==s for v in split_by_writer.values())}" for s in ("train","val","test")))
    print("Filters:", dict(counters))
    print("Important: writer-id 000 is excluded; split is by writer ID, never by image.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", required=True, help="Path to dataset/iam_words/words")
    ap.add_argument("--output", default="metadata_index.csv")
    ap.add_argument("--min-text-length", type=int, default=1, help="Use 3 to exclude very short words")
    ap.add_argument("--exclude-seg-err", action="store_true")
    ap.add_argument("--max-width", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_index(Path(args.image_root), Path(args.output), args.min_text_length, args.exclude_seg_err, args.max_width, args.seed)
