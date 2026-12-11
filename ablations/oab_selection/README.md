# Selecting OAB questions for Law

The candidate Law test set contains 3,995 questions, matching the size of Health Sciences in the reference release. It includes all 1,783 questions from other exams and 2,212 of the 8,692 OAB questions. The five Law demonstrations belong to the `dev` split.

We allocate the OAB slots in proportion to the original question count in each subject, using the largest-remainder method to assign whole numbers. Within each subject, we group questions by cosine distance using average-linkage hierarchical clustering. The subject's quota determines how many groups to form.

Each group contributes one question. We calculate each question's mean cosine similarity to all members of its group, then choose the most recent question among those scoring at or above the median. The notebook explains how we compare exam dates and break ties. [Selection notebook](analysis.ipynb)

## Prepare the embeddings

Run the commands from the repository root. If you have the deduplication cache, you can prepare the embeddings on CPU. Pass the directory containing the original JSONL files alongside the cache. The script checks the model revision and matrix integrity, then matches each OAB question to its cached embedding by its serialized text.

~~~bash
uv run --group notebook python ablations/oab_selection/prepare_embeddings.py \
  --cache output/semantic-deduplication-work/d547e636ea64cb171c8667e574360f9727243f5bea2d8552703be11ef8db7e00/embeddings \
  --dedup-inputs 'output/05 - deduplicated'
~~~

To recompute the embeddings on a GPU host, make the repository checkout and both splits of the Hugging Face Law dataset (`test` and `dev`) available there. The host also needs access to the pinned revision of Octen-Embedding-8B and an NVIDIA GPU with BF16 support and enough memory to run the model. The script uses the same Octen inference routine as deduplication.

~~~bash
uv run --group notebook python ablations/oab_selection/prepare_embeddings.py \
  --gpu --law output/fewshot-work/main/datasets/undergraduate/law
~~~

Both commands write to `output/oab-selection/embeddings` by default. Use `--output` to specify a new directory. If you generated the embeddings on another host, copy the entire directory back to the analysis host. The bundle contains `embeddings.npy`, `embedding_ids.txt`, `law_test.parquet`, and `manifest.json`. The ID file maps each row of the matrix to its OAB question. The Parquet file preserves the order of the original Law test set.

## Run the analysis on CPU

~~~bash
uv run --group notebook jupyter nbconvert --execute --to notebook \
  --output analysis.executed.ipynb --output-dir output/oab-selection \
  ablations/oab_selection/analysis.ipynb
~~~

By default, the notebook reads from `output/oab-selection/embeddings` and writes the results to `output/oab-selection/analysis`. Set `OAB_EMBEDDINGS_DIR` to the absolute path of the bundle if you stored it elsewhere. To rerun the analysis, set `OAB_ANALYSIS_DIR` to the absolute path of a new directory. The notebook verifies the input hashes and embedding order, then checks that the selection meets the subject quotas and follows the rule in every group.

## Read the results

- **Candidate test set.** Use `selected_ids.txt` to filter the Law test set from the same release, preserving the original order. See `item_decisions.parquet` for the group, representative, and selection decision for each item.
- **Tables and figures for the paper.** The CSV tables and PDF figures show how the test composition and the distribution of OAB exam years change. They also compare the selected representative with the medoid, the question with the highest mean similarity to its group. The similarity comparison uses the questions omitted by both rules.
