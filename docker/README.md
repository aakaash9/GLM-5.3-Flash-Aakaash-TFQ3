# TensorFold runtime image

The four-Spark launcher builds this Dockerfile from the recipe root. It fetches TensorFold at `81de26f649677aa72ae0034d4af6e010cd947038`, applies the 21 patches in filename order and compiles for GB10 (`sm_121`). The Dockerfile is shared with the original GLM recipe. Its introductory comments describe that recipe's EXL3 deployment.

The validated build inputs produce the local image tag `tensorfold-glm53-aakaash-tfq3:4f9152a4a92c`. The launcher can reuse this image or distribute it to workers during startup. The image contains the engine. The model and drafter are mounted separately from each Spark's Hugging Face cache. [Setup and launch](../README.md)
