"""Blend several public LeetCode datasets into one clean, one-row-per-problem table.

Sources (joined on title_slug):
  1. newfacade/LeetCodeDataset        (fallback) statements, python reference solution, tests, tags, split
  2. whiskwhite/leetcode-complete     acceptance/likes, multi-language starter code + accepted
                                      AI solutions (this is what makes it not python-only),
                                      covers problems missing from (1)
  3. zerotrac/leetcode_problem_rating Elo difficulty rating (contest problems only, optional)
  4. kreimben/leetcode_questions      similar_question_ids / hints (optional; skipped if the
                                      dataset can't be loaded)

Cleaning: HTML -> plain text, junk columns dropped (prompt/query/response/url/id/...),
duplicates removed by slug, frontend id and normalized statement text.

Usage:
    python blend_leetcode.py [--out data/leetcode_blend] [--no-ratings] [--no-similar]

Output: <out>/leetcode_blend.parquet (+ .jsonl for eyeballing) and <out>/stats.json
Needs: pip install datasets pandas pyarrow
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

RATINGS_URL = "https://raw.githubusercontent.com/zerotrac/leetcode_problem_rating/main/ratings.txt"


# ----------------------------------------------------------------------------- text cleaning
class _HTMLToText(HTMLParser):
    """Small HTML -> text converter that keeps <pre> blocks, lists and sup/sub readable."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.pre = 0

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.pre += 1
            self.out.append("\n")
        elif tag in ("p", "div", "br", "ul", "ol", "tr"):
            self.out.append("\n")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "sup":
            self.out.append("^")
        elif tag == "sub":
            self.out.append("_")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.pre = max(0, self.pre - 1)
            self.out.append("\n")
        elif tag in ("p", "div", "ul", "ol"):
            self.out.append("\n")

    def handle_data(self, data):
        self.out.append(data)


def clean_text(s) -> str:
    if not isinstance(s, str) or not s.strip():
        return ""
    if re.search(r"</?(p|div|pre|code|ul|li|strong|em|sup|sub|br)\b", s, re.I):
        p = _HTMLToText()
        p.feed(s)
        s = "".join(p.out)
    s = html.unescape(s)
    s = s.replace("\xa0", " ").replace("​", "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"\n\n(?=- )", "\n", s)  # tighten bullet lists
    return s.strip()


def norm_key(s: str) -> str:
    """Whitespace/punctuation-insensitive fingerprint of a statement for dupe detection."""
    return hashlib.md5(re.sub(r"[^a-z0-9]", "", s.lower()).encode()).hexdigest()


def as_list(x):
    if x is None:
        return []
    try:
        return list(x)
    except TypeError:
        return []


# ----------------------------------------------------------------------------- loaders
def load_hf(name: str) -> pd.DataFrame:
    from datasets import concatenate_datasets, load_dataset

    ds = load_dataset(name)
    frames = []
    for split, d in ds.items():
        df = d.to_pandas()
        df["_split"] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_leetcodedataset() -> pd.DataFrame:
    df = load_hf("newfacade/LeetCodeDataset")
    out = pd.DataFrame(
        {
            "title_slug": df["task_id"],
            "frontend_id": df["question_id"].astype("Int64"),
            "difficulty": df["difficulty"],
            "tags": [sorted(as_list(t)) for t in df["tags"]],
            "statement": df["problem_description"].map(clean_text),
            "python_starter_code": df["starter_code"],
            "python_solution": df["completion"],
            "python_entry_point": df["entry_point"],
            "python_tests": df["test"],
            "io_examples": [
                [{"input": e["input"], "output": e["output"]} for e in as_list(x)] for x in df["input_output"]
            ],
            "release_date": pd.to_datetime(df["estimated_date"]).dt.strftime("%Y-%m-%d"),
            "split": df["_split"],
        }
    )
    return out.drop_duplicates("title_slug")


def load_whisk() -> pd.DataFrame:
    df = load_hf("whiskwhite/leetcode-complete")
    # keep the most-submitted copy if a slug appears twice
    df = df.sort_values("total_submissions", ascending=False).drop_duplicates("title_slug")
    out = pd.DataFrame(
        {
            "title_slug": df["title_slug"],
            "frontend_id": pd.to_numeric(df["frontend_id"], errors="coerce").astype("Int64"),
            "title": df["title"],
            "difficulty": df["difficulty"],
            "tags": [sorted(as_list(t)) for t in df["topic_tags"]],
            "statement": df["content"].map(clean_text),
            "is_paid_only": df["is_paid_only"],
            "acceptance_rate": df["acceptance_rate"],
            "total_accepted": df["total_accepted"],
            "total_submissions": df["total_submissions"],
            "likes": df["likes"],
            "dislikes": df["dislikes"],
            "release_date": pd.to_datetime(df["created_at_approx"]).dt.strftime("%Y-%m-%d"),
            "example_tests": df["example_test_cases"],
            "starter_code": [
                [{"lang": c["lang"], "code": c["code"]} for c in as_list(x) if c.get("code")]
                for x in df["code_snippets"]
            ],
            # drop the generation prompt / timestamp columns, keep judge-accepted code per language
            "ai_solutions": [
                [
                    {"lang": s["lang"], "model": s["model"], "code": s["typed_code"]}
                    for x_ in [x]
                    for s in as_list(x_)
                    if s.get("typed_code")
                ]
                for x in df["solutions"]
            ],
        }
    )
    return out


def load_ratings() -> pd.DataFrame:
    with urllib.request.urlopen(RATINGS_URL, timeout=60) as r:
        text = r.read().decode("utf-8")
    from io import StringIO

    df = pd.read_csv(StringIO(text), sep="\t")
    return pd.DataFrame(
        {
            "title_slug": df["Title Slug"],
            "elo_rating": df["Rating"].round(1),
            "contest_slug": df["Contest Slug"],
            "contest_problem_index": df["Problem Index"],
        }
    ).drop_duplicates("title_slug")


def load_similar() -> pd.DataFrame:
    """Best effort: schema not verified, so look for a slug column and a similar-ids column."""
    df = load_hf("kreimben/leetcode_questions")
    slug = next((c for c in ("slug", "title_slug", "titleSlug") if c in df.columns), None)
    if slug is None:
        raise RuntimeError(f"no slug column in {list(df.columns)}")
    out = pd.DataFrame({"title_slug": df[slug]})
    for c in ("similar_question_ids", "hints"):
        if c in df.columns:
            out[c] = df[c]
    return out.drop_duplicates("title_slug")


# ----------------------------------------------------------------------------- blend
def first_nonempty(*vals):
    for v in vals:
        if isinstance(v, str):
            if v.strip():
                return v
        elif v is not None and not (isinstance(v, float) and pd.isna(v)) and v is not pd.NA:
            if not hasattr(v, "__len__") or len(v):
                return v
    return None


def blend(args) -> pd.DataFrame:
    stats = {}
    print("loading newfacade/LeetCodeDataset ...")
    a = load_leetcodedataset()
    print("loading whiskwhite/leetcode-complete ...")
    b = load_whisk()
    stats["rows_leetcodedataset"], stats["rows_whisk"] = len(a), len(b)

    # outer join so problems only present in whisk (non-python-benchmarked ones) are kept
    m = a.merge(b, on="title_slug", how="outer", suffixes=("_a", "_b"))
    stats["rows_joined"] = len(m)

    rows = []
    for r in m.to_dict("records"):
        py_starter = r.get("python_starter_code")
        starter = list(r["starter_code"]) if isinstance(r.get("starter_code"), list) else []
        if isinstance(py_starter, str) and py_starter.strip() and not any(c["lang"] == "python3" for c in starter):
            starter.append({"lang": "python3", "code": py_starter})
        rows.append(
            {
                "title_slug": r["title_slug"],
                "frontend_id": first_nonempty(r.get("frontend_id_a"), r.get("frontend_id_b")),
                "title": first_nonempty(r.get("title")),
                "difficulty": first_nonempty(r.get("difficulty_a"), r.get("difficulty_b")),
                "tags": first_nonempty(r.get("tags_a"), r.get("tags_b")) or [],
                "statement": first_nonempty(r.get("statement_b"), r.get("statement_a")) or "",
                "is_paid_only": r.get("is_paid_only"),
                "release_date": first_nonempty(r.get("release_date_a"), r.get("release_date_b")),
                "acceptance_rate": r.get("acceptance_rate"),
                "total_accepted": r.get("total_accepted"),
                "total_submissions": r.get("total_submissions"),
                "likes": r.get("likes"),
                "dislikes": r.get("dislikes"),
                "starter_code": starter,
                "ai_solutions": r["ai_solutions"] if isinstance(r.get("ai_solutions"), list) else [],
                "python_solution": r.get("python_solution"),
                "python_entry_point": r.get("python_entry_point"),
                "python_tests": r.get("python_tests"),
                "io_examples": r["io_examples"] if isinstance(r.get("io_examples"), list) else [],
                "example_tests": r.get("example_tests"),
                "split": r.get("split") if isinstance(r.get("split"), str) else None,
            }
        )
    df = pd.DataFrame(rows)

    if not args.no_ratings:
        try:
            df = df.merge(load_ratings(), on="title_slug", how="left")
            stats["with_elo_rating"] = int(df["elo_rating"].notna().sum())
        except Exception as e:  # network / format
            print(f"WARNING: skipping ratings ({e})")
    if not args.no_similar:
        try:
            df = df.merge(load_similar(), on="title_slug", how="left")
        except Exception as e:
            print(f"WARNING: skipping similar-questions source ({e})")

    # ---- cleanup / dedupe
    n0 = len(df)
    df = df[df["statement"].str.len() > 0]  # paid-only problems with no statement are useless
    stats["dropped_no_statement"] = n0 - len(df)

    # title: fall back to a readable version of the slug
    df["title"] = df["title"].where(df["title"].notna(), df["title_slug"].str.replace("-", " ").str.title())

    # richness score so dedupe keeps the most informative copy
    df["_score"] = (
        df["python_tests"].notna().astype(int) * 4
        + df["likes"].notna().astype(int)
        + df["ai_solutions"].map(len).clip(upper=3)
        + df["starter_code"].map(len).clip(upper=3)
    )
    df = df.sort_values("_score", ascending=False)
    n1 = len(df)
    df = df.drop_duplicates("title_slug")
    df = df[~(df["frontend_id"].notna() & df.duplicated("frontend_id", keep="first"))]
    df["_k"] = df["statement"].map(norm_key)
    df = df.drop_duplicates("_k")
    stats["dropped_duplicates"] = n1 - len(df)

    df = df.drop(columns=["_score", "_k"]).sort_values("frontend_id", na_position="last").reset_index(drop=True)

    stats["final_rows"] = len(df)
    stats["with_python_tests"] = int(df["python_tests"].notna().sum())
    stats["with_acceptance_stats"] = int(df["likes"].notna().sum())
    stats["with_multilang_starter"] = int((df["starter_code"].map(len) > 1).sum())
    stats["with_ai_solutions"] = int((df["ai_solutions"].map(len) > 0).sum())
    stats["difficulty"] = df["difficulty"].value_counts(dropna=False).to_dict()
    stats["split"] = df["split"].value_counts(dropna=False).to_dict()
    lang_counts = {}
    for sols in df["ai_solutions"]:
        for s in sols:
            lang_counts[s["lang"]] = lang_counts.get(s["lang"], 0) + 1
    stats["ai_solution_languages"] = dict(sorted(lang_counts.items(), key=lambda kv: -kv[1]))
    df.attrs["stats"] = stats
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/leetcode_blend")
    ap.add_argument("--no-ratings", action="store_true", help="skip zerotrac Elo ratings")
    ap.add_argument("--no-similar", action="store_true", help="skip kreimben similar questions/hints")
    args = ap.parse_args()

    df = blend(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "leetcode_blend.parquet", index=False)
    df.to_json(out / "leetcode_blend.jsonl", orient="records", lines=True, force_ascii=False)
    (out / "stats.json").write_text(json.dumps(df.attrs["stats"], indent=2, default=str), encoding="utf-8")
    print(json.dumps(df.attrs["stats"], indent=2, default=str))
    print(f"\nwrote {out / 'leetcode_blend.parquet'}")


if __name__ == "__main__":
    main()
