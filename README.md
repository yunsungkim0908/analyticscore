# AnalyticScore

This repository contains code for the paper ["Principled Design of Interpretable Automated Scoring for Large-Scale Educational Assessments"](https://www.arxiv.org/abs/2511.17069) (Kim et al., 2025)

## Abstract
AI-driven automated scoring systems offer scalable and efficient means of evaluating complex student-generated responses. Yet, despite increasing demand for transparency and interpretability, the field has yet to develop a widely accepted solution for interpretable automated scoring to be used in large-scale real-world assessments. This work takes a principled approach to address this challenge. We analyze the needs and potential benefits of interpretable automated scoring for various assessment stakeholder groups and develop four principles of interpretability -- **F**aithfulness, **G**roundedness, **T**raceability, and **I**nterchangeability (**FGTI**) -- targeted at those needs. To illustrate the feasibility of implementing these principles, we develop the **AnalyticScore** framework for short answer scoring as a baseline reference framework for future research. In terms of scoring accuracy, AnalyticScore outperforms many uninterpretable scoring methods and is, on average, within 0.06 QWK of the uninterpretable SOTA across 10 items from the ASAP-SAS dataset. By comparing against human annotators conducting the same featurization task, we further demonstrate that the featurization behavior of AnalyticScore aligns well with that of humans.


## Installation
Go to the root of the repository and run the following commands:
```
conda create --name as python=3.12
conda activate as
pip install -e .
cd analyticscore
pip install -r requirements.txt
```
These commands will create a conda environment named `as` and install the required packages. All source code is contained in the directory named `analyticscore`.

Once you've completed this setup, set the following variables:
1. Make sure you have `OPENAI_ORG_ID` and `OPENAI_API_KEY` environment variables set
2. In `const.py`, replace `WANDB_ENTITY='[WANDB_ENTITY]'` with your ID
