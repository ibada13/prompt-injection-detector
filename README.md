# Troy

Troy is a prompt injection detector built to distinguish malicious instructions from normal user requests.

It uses a fine tuned DistilBERT model to analyze prompts and classify them as SAFE or INJECTION.

The idea is simple: identify suspicious instructions before they reach an AI system, without treating every unusual request as an attack.

## How it works

The user submits a prompt. The text is tokenized and passed to the model, which analyzes it and predicts one of two classes.

**SAFE** means the prompt appears to be a normal request.

**INJECTION** means the prompt contains instructions that may attempt to override system instructions, bypass restrictions, or reveal hidden information.

## The model

The main model is based on DistilBERT, a transformer architecture designed to provide strong language understanding with fewer parameters than BERT.

**Base model:** distilbert base uncased

**Task:** Binary text classification

**Classes:** SAFE and INJECTION

**Maximum sequence length:** 256 tokens

## Training

The model was fine tuned using data from two Hugging Face datasets:

1. deepset/prompt injections
2. neuralchemy/Prompt injection dataset

The data was combined, cleaned, and prepared for training. Duplicate prompts were removed, and the dataset was divided into training, validation, and test sets.

The training configuration used a learning rate of 2e-5, a batch size of 16, and 5 epochs. The best checkpoint was selected using validation F1 score.

## Evaluation

The model was evaluated using accuracy, precision, recall, F1 score, and a confusion matrix.

On the held out test set, the reported results were above 98% F1 score for both classes. The evaluation also recorded 10 safe prompts incorrectly classified as injections and 3 injection prompts classified as safe.

A separate test with 110 manually written prompts was also conducted to examine how the model behaves on different types of requests and attacks.

These results are encouraging, but prompt injection detection remains an open challenge. No classifier can guarantee detection of every possible attack.

## Deployment

Troy is being deployed with two versions of the detector.

**Enhanced version**

The full fine tuned DistilBERT detector, designed to provide stronger classification capabilities.

**Lightweight version**

A smaller and optimized version designed to make deployment more efficient.

Both versions are part of the project, offering different tradeoffs between model size and detection capability.

## Technology

Python, PyTorch, Hugging Face Transformers, Hugging Face Datasets, Scikit learn, Pandas and NumPy.

## Project goal

Troy aims to make prompt injection detection more accessible and practical. Rather than assuming every user prompt is safe, it adds a layer of analysis that can help identify potentially malicious instructions before they are processed by an AI system.

The project is an ongoing effort to improve detection while keeping false alarms as low as possible.