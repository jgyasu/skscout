# Privacy and safety

skscout sends information about your data to an LLM, and runs what the LLM proposes. This
page says exactly what that means.

## What the LLM sees

If you use a hosted LLM, this information leaves your machine:

- the number of rows and columns
- column names and types, and the share of missing values
- mean, standard deviation, minimum and maximum of numeric columns
- the number of distinct values of other columns
- for classification, the number of classes and their shares, but not their labels
- for regression, the mean, standard deviation and some percentiles of the target
- the blueprints with their scores and error messages

Only the first 50 columns are described one by one.

It does **not** receive any rows. Three details are worth knowing:

- **Column names are sent as they are.** Rename columns whose names are confidential.
- **Minimum and maximum are real values** from your data.
- **Error messages may quote data**, as in `could not convert string to float: 'Jane'`.
  Text values from your dataset are masked before the message is sent. Numbers are not.

To keep everything on your machine, [use a local model](user_guide.md#choosing-an-llm).

## What the LLM's answers can do

The LLM answers with text, and that text is never run as arbitrary code. It is checked first,
and may only construct estimators from the
[supported packages](user_guide.md#which-models-can-be-proposed), with plain values such as
numbers, strings and lists as arguments. Imports, attribute access, functions and
arithmetic are rejected.

```{warning}
This is not a sandbox. The estimators run with your permissions, and some of them have
parameters that read or write files. There is also no limit on the time or the memory that
a model uses. If you do not trust the LLM or the data, run skscout in a container.
```
