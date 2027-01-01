# Experiments

One dated report per experiment. Guides link here for evidence; they do not repeat the numbers.

| Report | Outcome |
|---|---|
| [2027-01-01 Host threads and batch size on a shared machine](2027_01_01_host_threads_on_a_shared_machine.md) | One torch thread in the training process gives 6–29% more lines/s (more under load); 128 lines per batch train ~1.5× and 256 ~1.8× the lines/s of 64; more workers and DDP on a busy machine help little. |
| [2027-01-01 CTC screening with synthetic errors](2027_01_01_ctc_screening_with_synthetic_errors.md) | Defaults keep 95–99% of clean lines of four or more words (84–100% of shorter ones) and handle 90% of synthetic corruptions: wrong words of three or more letters in nine of ten cases or more, wrong ends mostly by a correct trim, whole wrong transcriptions always, changes of one or two letters rarely. Counting bad frames instead of characters dropped up to 89% of clean lines. |
| [2026-12-31 Line quality and degradation on B-MOD](2026_12_31_line_quality_and_degradation_on_bmod.md) | Blurred lines are hard, not unreadable (blurriest tenth 6.1% CER; 37 of 52,091 lines above 50%): no filtering by sharpness. Blur and low resolution barely matter; contrast loss and noise hurt weak lines far more; image statistics after augmentation predict errors poorly. |
| [2026-12-31 Training throughput on B-MOD](2026_12_31_training_throughput_on_bmod.md) | Channels-last convolutions, copies that do not wait for the GPU and the fused AdamW train 15–21% more lines per second with the same losses; training stays host-bound. CUDA graphs decode a decoder-only batch of realistic lengths 4.8× faster. |
| [2026-12-31 Fine-tuning a line model into a window model](2026_12_31_line_to_window_finetuning_on_bmod.md) | Full fine-tuning for 4,000 extra steps reads windows at 1.12% CER (0.96% from scratch in 20,000 steps) and keeps line accuracy; LoRA 1.48% with a tenth of the trainable parameters; freezing backbone and encoder together 2.76%. The memory saving comes from the frozen backbone. |
| [2026-12-31 Windowed inference on B-MOD](2026_12_31_windowed_inference_on_bmod.md) | Reading pages through windows matches whole lines (1.230% against 1.222% CER) but is not faster (456 against 605 lines/s at equal batch size); long lines read in overlapping chunks lose nothing measurable. CUDA graphs decode a batch of windows 6.5× faster. |
| [2026-12-30 Decoder-only on B-MOD](2026_12_30_decoder_only_on_bmod.md) | Validation CER 2.75% against 2.22% for the encoder–decoder of the same size after 20,000 steps, with the gap still closing; the auxiliary CTC loss (1.19%) matters more than the architecture. |
| [2026-12-30 Window training on B-MOD](2026_12_30_window_training_on_bmod.md) | Windows read at 0.96% CER with 99.95% correct line counts; single-line CER 1.19% → 1.22% with half of the batches spent on windows. |
| [2026-12-29 Window labels on real lines](2026_12_29_window_labels_on_real_lines.md) | No label errors visible at cuts, which are made only next to confidently read characters; 11% (Brno) and 23% (B-MOD) of the draws are rejected. |
| [2026-12-29 Auxiliary CTC loss](2026_12_29_auxiliary_ctc_loss.md) | Brno validation CER 40.4% → 10.6%, B-MOD 2.11% → 1.17%: the encoder–decoder learns to read from the start. |
| [2026-12-29 CTC and encoder–decoder on B-MOD](2026_12_29_bmod_ctc_and_encoder_decoder_baselines.md) | Validation CER 1.09% (CTC) and 2.11% (encoder–decoder): the encoder–decoder learns from real images. |
| [2026-12-29 PAGE glyph alignment on B-MOD](2026_12_29_page_glyph_alignment_on_bmod.md) | 515,400 lines prepared, none skipped; 15,897 of 15,898 injected glyph alignments recovered. |
| [2026-12-25 CTC alignment accuracy](2026_12_25_ctc_alignment_accuracy.md) | Boundaries within 4 px for 95% of synthetic units; 4,398 of 4,415 Brno lines aligned. |
| [2026-12-25 Encoder–decoder from scratch](2026_12_25_encoder_decoder_from_scratch.md) | 1.5% CER on rendered strings, but about 89% on Brno handwriting. |
| [2026-12-25 PERO export parity](2026_12_25_pero_export_parity.md) | The export runs in unmodified PERO OCR with the same CER as our engine-layout evaluation (3.80%). |
| [2026-12-25 Line cropper comparison](2026_12_25_line_cropper_comparison.md) | Our crops match PERO's with `INTERP = 2`; PERO's default `INTERP = 0` breaks some lines. |
| [2026-12-25 Fine-tuning the universal CTC model](2026_12_25_finetune_universal_ctc_on_brno.md) | Brno validation CER 4.34% → 3.76% in 1,500 steps. |
| [2026-12-25 Training throughput](2026_12_25_training_throughput.md) | 720 lines/s on an RTX 4090 at batch 128; small batches are CPU-bound. |
| [2026-12-24 Legacy CTC import](2026_12_24_legacy_ctc_import_parity.md) | Imported PERO weights give identical logits. |
| [2026-12-24 Augmentation cost](2026_12_24_augmentation_cost.md) | 1,300–1,400 lines/s per CPU core; 4.4 ms per batch on the GPU. |
| [2026-12-24 Crop margins](2026_12_24_crop_margins.md) | Margins leave the plain crop unchanged up to JPEG noise and add 29% to the size of Brno_HWR. |
| [2026-12-24 Data loading throughput](2026_12_24_data_loading_throughput.md) | 4,600–6,750 lines/s with 8 workers; the 10M-line index starts in 1.6 s. |

## Adding a report

1. Copy [TEMPLATE.md](TEMPLATE.md) to `YYYY_MM_DD_goal_of_the_experiment.md`: the date the experiment was
   run, then its goal in a few words.
2. Put configs, scripts, small plots or tables in a directory with the same name, without `.md`, and link
   them from the report. Datasets, weights, run outputs and private paths stay out of the repository.
3. Add a row at the top of the table above.
4. If the result changes a default, a recommendation or a known limit, update the guide and link the report.

Report failed and inconclusive experiments too. A finished report is a record: correct errors in it, but
describe a repeated or extended experiment in a new report that links to the old one.
