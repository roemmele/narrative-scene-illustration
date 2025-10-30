# Narrative Scene Illustration

The code in this repo is associated with the paper [LLMs Behind the Scenes: Enabling Narrative Scene Illustration](https://arxiv.org/pdf/2509.22940).

The SceneIllustrations dataset presented in the paper is available on the Huggingface Hub: [huggingface.co/datasets/roemmele/SceneIllustrations](https://huggingface.co/datasets/roemmele/SceneIllustrations).

## Prompts

If you're looking just for the LLM prompts used to implement the scene illustration pipeline and the criteria-based evaluation procedure, see prompts_readme.ipynb.

## Scripts

The code used to implement all the procedures decribed in the paper is represented here. I've included some example configuration files (example_configs/) and input data (example_data/stories.txt) to demonstrate how this code was run. To run the example commands below, you'll need to specify your own API keys in credentials.json.

Note: As of October 2025, the version of Anthropic Claude utilized in the paper (claude-3-5-sonnet-20240620) is no longer accessible. The following examples have been tested with claude-3-7-sonnet-20250219 as the LLM, but this model version may also become unavailable in the future as well.

### Setup

This code was developed using Python 3.12.

Install dependencies: `pip install -r requirements.txt`

Add your own keys for the model APIs to credentials.json.

### Example: splitting stories into fragments

(`cd scripts/`)
`python run/run_fragmentation.py -config ../example_configs/fragmentation_config.json`

(This will create the directory example_data/outputs/ and save the output files there)

### Example: transforming fragments into "caption" scene descriptions

`python run/run_description_generation.py -config ../example_configs/captioning_config.json`

### Example: generating images (illustrations) from scene descriptions

`python run/run_illustration.py -config ../example_configs/illustration_config.json`

### Example: generating evaluation criteria sets from fragments

`python run/run_criteria_generation.py -config ../example_configs/criteria_generation_config.json`

### Example: applying criteria to illustrations in order to score them

`python run/run_criteria_based_image_evaluation.py -config ../example_configs/rating_config.json`





