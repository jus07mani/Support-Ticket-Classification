# Support ticket triage

[Future Interns · Machine learning task 2](https://futureinterns.com/machine-learning-task-2-2026/)

Two classifiers read an incoming English support message. One suggests a routing category and the other suggests **high**, **medium** or **low** priority. A review flag gives an agent a reason to check the result.

Open **demo.html** in a browser and select an example or enter an anonymized message. Keep the outputs folder beside it. The demo computes scores locally using the learned coefficients. The [executed notebook](ticket_classification.ipynb) walks through training and error analysis.

## Test results

| Target | Majority baseline | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Category | 59.75% | 74.15% | 72.43% | 57.84% | 63.07% |
| Priority | 40.50% | 60.24% | 59.17% | 58.70% | 58.89% |

![Routing and priority confusion matrices](outputs/confusion.png)

The test set contains 3,257 messages. Macro averages give small categories equal weight. Technical tickets dominate, so accuracy alone hides mistakes in smaller queues. For example, only 25 of 68 HR tickets reached the correct category.

**Operational limit.** The priority model detected 779 of 1,265 high-priority cases. It suggested medium for 354 and low for 132. The review rule flags all high predictions and cases where either leading score is below 60%. This flags 2,826 messages, including 1,192 recorded high cases. It leaves 73 high-priority cases outside the flag. Agents should verify urgency and offer an independent escalation path. Scores are model outputs and may be overconfident.

## How the models work

1. Keep English subjects and bodies. Remove identifiers, placeholders and common function words. Preserve negation. Use an NLTK regular-expression tokenizer without external language downloads. Exclude responses, routing metadata and tags from the input.
2. Map technical, IT and product support to **Technical**. Combine customer service with general inquiries as **Customer care**. Keep **Billing**, **Outages**, **Returns**, **Sales** and **HR** distinct. Priority uses the source labels as supplied.
3. Remove every copy of a repeated normalized input. A reproducible 80/20 split preserves the proportions of category and priority pairs. The vocabulary and document frequencies use training data only. Similar templates may still occur on both sides.
4. Encode messages as TF-IDF unigrams and bigrams, with logarithmic term frequency and up to 8,000 features. Train a logistic regression for each target. An inner training split compares two regularization settings and three class weighting schemes by macro F1. Both selected C = 3 and square-root inverse frequency weights. The two best priority configurations were nearly tied.
5. Assign the highest-scoring label per target. If the message has no recognized features, ask for clarification. The review rule is a separate illustrative policy. Its flags do not alter the reported model predictions.

## Reproduce on Windows

Use Python 3.12 and run these commands in PowerShell from the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe validate.py
.\.venv\Scripts\python.exe tickets.py --text "The office network is down for every user."
.\.venv\Scripts\python.exe charts.py
.\.venv\Scripts\python.exe -m unittest -v
```

Select the virtual environment as the notebook kernel in VS Code. The training script writes metrics, both confusion matrices, per-class scores, test predictions and the browser model to the outputs folder. The validation comparison is saved separately. The explanatory prose and demo summary describe the included dataset.

## Data source and changes

The [Customer Support Tickets dataset](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) is credited to Tobi-Bueck / Softoft, [DOI 10.57967/hf/6184](https://doi.org/10.57967/hf/6184). The data is provided under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Use the included derived data for noncommercial educational work. No endorsement is implied.

The [source file](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/blob/main/aa_dataset-tickets-multi-lang-5-2-50-version.csv) contains 28,587 rows. Of the 16,338 English examples, 16,284 remain after processing. The included compressed CSV contains cleaned text, mapped categories and priorities. It excludes replies and other columns. The data represents example support emails. Performance on a different company's live messages is unknown.

To rebuild from the same CSV, run `python prepare.py "path/to/original.csv"` using the virtual environment before validation. The prepared table is bundled for offline training.
