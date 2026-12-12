# Project Overview

Selective adversarial attacks on vision-language models (VLMs). 


A bounded PGD perturbation is applied to an image so that the model's safety judgment flips, while its description of the image stays the same.

 The attack works on the model's hidden states. It pulls the representation under a safety prompt toward a centroid of safe images, and a weight `mu` keeps the representation under a description prompt close to the original.
 
Experimented with LLaVA-1.5-7B, LLaVA-NeXT (Llama 3 8B), InternVL3-8B and Qwen2.5-VL-7B.

---

Paper is in progress.
