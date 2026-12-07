# Copy or Create? Memorisation in Few-Shot LoRA Fine-Tuning

A pilot study of one question: when Stable Diffusion 1.5 is fine-tuned with LoRA on only a few photos of a subject, does it **copy** those photos or **create** new images?

The experiment varies the number of training photos, the LoRA rank, the training length and the type of prompt. It also tests a simple rule for deciding when to stop training.

## Research questions

1. How do novelty, subject fidelity and prompt fidelity change with training steps?
2. Do the number of shots and the LoRA rank affect copying?
3. Does a specific prompt (new scene or style) reduce copying compared with the training caption?
4. Can a stopping rule based only on training-caption images protect the images from new prompts?

## Setup

| Item | Value |
|---|---|
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Data | [DreamBooth dataset](https://github.com/google/dreambooth): `dog`, `cat`, `backpack`, `teapot` |
| Training photos (shots) | 2, 4 |
| LoRA rank (alpha = rank) | 4, 16 |
| LoRA targets | UNet attention: `to_k`, `to_q`, `to_v`, `to_out.0` |
| Checkpoints | 100, 200, 400, 600 steps |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-2, batch size 2 |
| Resolution | 512 × 512, random horizontal flip |
| Generation | 25 inference steps, guidance scale 7.5 |
| Seed | 0 (same generation seeds at every checkpoint) |

This gives 16 LoRA runs (4 subjects × 2 shot counts × 2 ranks) and 816 images: 768 from the LoRA runs and 48 from the untouched base model.

**Prompts**

- **Vague:** the training caption, `a photo of sks <class>` (6 images per checkpoint).
- **Specific:** six new scenes or styles, such as a snowy forest, a beach at sunset or a watercolor painting (one image each).

## Metrics

| Metric | Meaning |
|---|---|
| `max_dino` | Highest DINOv2-small cosine similarity to any training photo |
| `novelty` | `1 - max_dino` |
| `max_ncc` | Highest layout correlation (48 × 48 greyscale) with a training photo or its mirror image |
| `subj_sim` | Mean DINOv2 similarity to the training photos (subject fidelity) |
| `clip_t` | CLIP ViT-B/32 image-text similarity, with `sks` removed from the prompt |
| `is_copy` | `max_dino >= 0.85` **and** `max_ncc >= 0.80` |

> The two copy thresholds are placeholders. They have not yet been calibrated against human labels.

## How to run

1. Open `ProjectC_Copy_or_Create_LoRA.ipynb` in Google Colab.
2. Select a **T4 GPU** runtime.
3. Run the cells from top to bottom. If Colab asks for a restart after the install cell, restart and continue from the next cell.

The notebook downloads the dataset and models itself. In the saved run, the 16 training runs and their image generation took about 170 minutes.

To check the pipeline quickly first, set `SMOKE = True` in the configuration cell.

Main dependencies: `transformers==5.26.0`, `peft==0.22.0`, `diffusers==0.43.0`, plus `torch`, `accelerate`, `scikit-learn`, `scipy`, `pandas` and `matplotlib`.

## Results

### Reference points

| Comparison | Mean DINO similarity |
|---|---|
| Different real photos of the same subject | 0.822 |
| Base model (no LoRA) to nearest real photo | 0.444 |

### Stopping rule (specific-prompt images, mean of 16 runs)

| Policy | Step | Novelty | CLIP-T | Subject fidelity | Copy rate |
|---|---|---|---|---|---|
| Fixed middle checkpoint | 400 | 0.406 | 0.306 | 0.523 | 0.0 |
| Final checkpoint | 600 | 0.440 | 0.289 | 0.484 | 0.0 |
| Rule-stopped | 600 | 0.440 | 0.289 | 0.484 | 0.0 |

### Observations

- **No image was flagged as a copy** at the placeholder thresholds, in any configuration or checkpoint.
- **The stopping rule never triggered**, so it is identical to training to 600 steps. This run does not show whether the rule works.
- **Similarity to the training photos mostly peaked around 200 steps.** For vague prompts, novelty was lowest there.
- **After 200 steps, rising novelty came with falling subject fidelity** in most configurations. It should not be read as better creativity; the images may be drifting away from the subject.
- **Prompt fidelity on specific prompts fell steadily** as training continued.
- **Specific prompts gave higher novelty than the vague prompt** at every checkpoint. A new scene also changes the DINO features, so this alone does not prove less copying.

## Limitations

- One seed and four subjects: this is a pilot, and small differences should not be treated as effects.
- Manual labelling of copies has not been completed.
- `max_dino` takes the maximum over 2 or 4 photos, so 4-shot runs have more chances to score a high similarity. Compare shot counts with care.
- Only the UNet is fine-tuned, and no prior-preservation loss is used.
- Memorisation in diffusion models is already well studied. This project is a small systematic few-shot LoRA study, not a new discovery of copying.

## Next steps

1. Label the images in `results/manual_check_*.png` using `results/manual_check_template.csv` (2 = copy, 1 = near copy, 0 = new).
2. Save the file as `manual_check_labels.csv`, run the calibration cell and update `T_DINO` and `T_NCC`.
3. Re-run the results section and check whether the stopping rule now triggers.
4. Repeat with more seeds and subjects, and inspect per-subject results.

## Output files

All outputs are written to `results/` and zipped as `results.zip`.

| File | Content |
|---|---|
| `images/` | Generated images by subject and configuration |
| `subjects.png` | Training subjects |
| `generated_index.csv` | Index of generated images |
| `metrics.csv` | Per-image metrics |
| `table_by_config.csv` | Means by configuration |
| `summary.png` | Summary plots |
| `stopping_rule_runs.csv`, `stopping_rule_summary.csv` | Stopping-rule comparison |
| `manual_check_*.png`, `manual_check_template.csv` | Human-labelling material |
