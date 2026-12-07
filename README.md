# LeetCode Blend

LeetCode Blend combines several public LeetCode datasets into a single, deduplicated table containing one row per problem.

The current build contains **4,033 unique problems** in both Parquet and JSON Lines formats.

## Output

The generated files are stored in `data/leetcode_blend/`:

| File | Description |
| --- | --- |
| `leetcode_blend.parquet` | Primary dataset file |
| `leetcode_blend.jsonl` | Human-readable JSON Lines copy |
| `stats.json` | Row counts and generated statistics |

The Parquet file is the recommended format for data pipelines and Hugging Face datasets.

## Dataset Fields

Each row includes:

- `title_slug`, `frontend_id`, `title`, `difficulty`, and `tags`
- `statement` and `release_date`
- `is_paid_only`
- LeetCode statistics such as acceptance rate, likes, dislikes, accepted submissions, and total submissions
- `starter_code`, a list of starter snippets for up to 19 languages
- `ai_solutions`, a list of judge-accepted solutions with language and model
- `python_solution`, `python_entry_point`, `python_tests`, and `io_examples`
- `example_tests`
- Optional Elo contest ratings and contest metadata
- Optional similar-question IDs and hints
- `split`, where available from the source dataset

The `split` field comes from `newfacade/LeetCodeDataset`: 2,641 training rows and 228 test rows. Problems not present in that source have a null split.

## Sources

`blend_leetcode.py` merges the following public datasets:

1. [`newfacade/LeetCodeDataset`](https://huggingface.co/datasets/newfacade/LeetCodeDataset) - problem statements, Python solutions, tests, tags, and temporal splits
2. [`whiskwhite/leetcode-complete`](https://huggingface.co/datasets/whiskwhite/leetcode-complete) - metadata, starter code, accepted solutions, and statements for additional problems
3. [`zerotrac/leetcode_problem_rating`](https://github.com/zerotrac/leetcode_problem_rating) - optional Elo ratings and contest metadata
4. [`kreimben/leetcode_questions`](https://huggingface.co/datasets/kreimben/leetcode_questions) - optional similar-question IDs and hints

Datasets are joined primarily by `title_slug`. If an optional source cannot be downloaded or loaded, the script warns and continues without that source.

## How It Works

1. Loads the source datasets.
2. Converts LeetCode HTML statements to plain text.
3. Merges records on `title_slug`.
4. Prefers complete statements and richer records.
5. Removes duplicates by slug, frontend problem ID, and normalized statement text.
6. Writes Parquet, JSONL, and statistics files.

For HTML cleaning, `<pre>`, paragraphs, lists, superscripts, and subscripts are preserved as readable text where practical.

## Requirements

- Python 3.9 or newer
- Internet access for the Hugging Face and GitHub sources

Install the Python dependencies:

```bash
pip install datasets pandas pyarrow huggingface_hub
```

## Usage

Generate the default output:

```bash
python blend_leetcode.py
```

Choose another output directory:

```bash
python blend_leetcode.py --out data/leetcode_blend
```

Skip optional Elo ratings:

```bash
python blend_leetcode.py --no-ratings
```

Skip the optional similar-questions source:

```bash
python blend_leetcode.py --no-similar
```

Both flags can be combined. `--no-ratings` and `--no-similar` are useful for faster or offline-oriented runs.

## Upload to Hugging Face

`upload.py` uses `huggingface_hub` to upload the repository directory to `shanecandoit/leetcode_blend` as a dataset.

Authenticate once and run:

```bash
huggingface-cli login
python upload.py
```

`upload.py` uploads the entire repository directory, so build artifacts and any local files you do not want published should be removed or excluded first.
