# Glossary

The words this project uses in a special way. Only words a page or a notebook links are here; a word in a
definition that is itself a term is linked.

## The project

| Term | What it means |
| --- | --- |
| <a id="dataset"></a>dataset | A published set of brain recordings with the text that was read or heard. Each has a short id (`zuco1`) that every command and [pin](#pin) uses. |
| <a id="montage-agnosticism"></a>device and montage agnosticism | Property 3 of a thought embedding: train on one cap or dataset, score on another. Each [stream](#stream) carries its [montage](#montage) so one model can read many caps. |
| <a id="dotenv"></a>`.env` | A git-ignored file at the [workspace](#workspace) root. It gives a default to any `THE_*` variable the shell left unset or empty. Nothing else is read from it. |
| <a id="facade"></a>facade (`the`) | The crate that re-exports every library crate under a short name (`the::store`, `the::ir`), so Rust code needs one dependency. It also opens the default store for a caller (`the::open_store`). The program `the-cli` and the Python extension `the-py` are not libraries, so they are not re-exported. |
| <a id="falsifiability"></a>falsifiability | Property 5 of a thought embedding: its score must beat brain-free [floors](#floor), which are scores made without the brain signal (from length or gaze). |
| <a id="gate"></a>gate | The check a [phase](#phase) must pass before the next phase starts. |
| <a id="host"></a>host | A program that uses the library crates and sets up logging for them: the `the` binary, the Python package, the benchmarks, tests. |
| <a id="loso"></a>LOSO | Leave one subject out: train on every subject but one, test on the one left out, once per subject. It is the test of subject invariance. |
| <a id="phase"></a>phase | A step of the build plan, numbered from 0. Each crate belongs to one: the store is phase 0, THE-IR and ingestion are phase 1, views and evaluation are phase 2. |
| <a id="stub"></a>stub (`.pyi`) | A file that tells type checkers the types of the compiled Python extension. The stubs are written by `the-stub-gen` from the built extension, and are never edited by hand. |
| <a id="thought-embedding"></a>thought embedding | What the project learns: a vector made from a neural recording of someone taking in or producing language (reading, hearing, imagining or thinking it), placed in the same space as the text. It must have the five properties named in this table. |
| <a id="workspace"></a>workspace | The folder that holds `experiments/catalog.toml`: the root of the repository's Rust workspace. It is found from any folder inside it. |
| <a id="zuco"></a>ZuCo | The Zurich Cognitive Language Processing Corpus: EEG and eye tracking of people reading English sentences. Two releases are implemented, `zuco1` and `zuco2`. |

## The store

| Term | What it means |
| --- | --- |
| <a id="artifact"></a>artifact | A finished, checked folder of files plus its [manifest](#manifest), kept under its [key](#key). Its files never change. Example: one lowered recording. |
| <a id="cancel"></a>cancel | A shared stop flag. A long [producer](#producer) checks it between steps. Once it is set the producer stops and nothing is published. `Store::verify_many` and `Store::gc_cancellable` take one too. A cancel also wakes every thread waiting on it and fires its children; [Waiting](architecture.md) lists its calls. |
| <a id="canonical-parameters"></a>canonical parameters | The one fixed way parameters are written before hashing: field names sorted, and `350.0` written as `350`. Equal parameters then always give one [key](#key). NaN and infinity are refused. |
| <a id="closure"></a>closure | A hash of what one producer's crate alone compiles: its normal and build dependencies for every target, each registry package by name, version, source and checksum. Source code is not hashed. The hashes live in `closures.lock`. More in [Re-keying](architecture.md). |
| <a id="early-cutoff"></a>early cutoff | Skipping work whose real inputs did not change. A recipe that reads one file group takes that group's hash as [input](#input), so it keeps its key when other files of the artifact change. |
| <a id="fingerprint"></a>fingerprint | The BLAKE3 of a source file that lives outside the store. It is remembered in `sources/`, so an unchanged file is hashed once. A [recipe](#recipe) takes it as the [input](#input) that stands for the file. More in [The store on disk](architecture.md). |
| <a id="gc"></a>GC (garbage collection) | Removes artifacts no [pin](#pin) reaches, old [staging](#staging), old [quarantine](#quarantine) and the [fingerprint](#fingerprint) records of source files that are gone. It only reports unless told to apply. What it spares and when it refuses is in [The store on disk](architecture.md). |
| <a id="hit"></a>hit | The store already had the artifact, so nothing was computed. It is one of the four outcomes. A build run again on unchanged files finds a hit for every unit, recording and index. |
| <a id="input"></a>input | The key, group hash or [fingerprint](#fingerprint) of something an artifact is computed from. The order of inputs is part of the key. [GC](#gc) keeps an input only when it is an artifact's key. |
| <a id="key"></a>key | 32 bytes, shown as 64 hex characters: the BLAKE3 of a [recipe](#recipe), and the artifact's name in the store. The same type also holds every file hash. |
| <a id="kind"></a>kind | What an artifact is, as a dotted name: `ir.recording`, `zuco1.l2`, `view.epochs`. Part of the key. |
| <a id="manifest"></a>manifest | `manifest.json`, written last beside an artifact's files: format, key, [recipe](#recipe), every file's size and BLAKE3 in path order, output hash, timings. Its presence means the artifact is complete. This build writes and reads format 1 only. |
| <a id="mmap"></a>memory map (mmap) | Reading a file as if it were memory, with no copy. Safe here because a published artifact file is never rewritten. |
| <a id="per-key-lock"></a>per-key lock | A lock file, `locks/<key>.lock`, that only one program can hold at a time. So at most one producer per key runs on a machine. A keyed-after producer cannot hold it while it runs: its key is not known yet. |
| <a id="pin"></a>pin | A name that points at a key (`dataset.zuco1`). [GC](#gc) keeps a pinned artifact, its [inputs](#input), and theirs in turn. An artifact reached only through a group hash is not kept. So a build pins both `source.<id>` and `dataset.<id>`. |
| <a id="producer"></a>producer | The code that makes an artifact, named by a name, a version and a [closure](#closure) (`the-view/epochs` at `EPOCHS_VERSION`). Bump the version when its output changes. |
| <a id="publish"></a>publish | Make an artifact visible. Files are written in [staging](#staging) and hashed, the [manifest](#manifest) is written, all is flushed to disk, then the folder is renamed into `objects/`. All or nothing. |
| <a id="quarantine"></a>quarantine | Where an artifact is moved when a file, its file list or its manifest fails the check. It is never served; the next request makes it again. [GC](#gc) clears old ones. |
| <a id="re-key"></a>re-key | To give an artifact a new [key](#key), because something in its [recipe](#recipe) changed: its kind, an input, a parameter or its producer. The artifact is then computed again under the new key, and so is everything that takes it as an input. |
| <a id="recipe"></a>recipe | Everything that decides an artifact: its [kind](#kind), its [inputs](#input) in order, its [parameters](#canonical-parameters) and its [producer](#producer). Two recipes with the same key are the same computation. |
| <a id="staging"></a>staging | The private folder under `tmp/` that a [producer](#producer) writes into. Nothing in it is visible until it is [published](#publish). |
| <a id="stamp"></a>stamp | A small record, `stamps/<key>.json`, of the manifest's hash and of each file's size, times and file number (inode) at the last full hash. While they still match, the files are not hashed again. |
| <a id="store"></a>store | The folder (`res/store` by default) and the code that keep every expensive result as an [artifact](#artifact): computed once, named by its [key](#key), checked when read. |
| <a id="tier-remote"></a>tier (remote tier) | A second place that holds whole artifacts, such as a mounted Drive folder (`DirTier`). Misses are fetched from it and checked; new artifacts are copied to it. It outlives a throwaway machine. |

## THE-IR

| Term | What it means |
| --- | --- |
| <a id="aggregate"></a>aggregate | A recording that is an average over subjects. It counts as no subject, so nothing that is scored per subject runs on it. |
| <a id="capability"></a>capability | Something a dataset's contents allow, as a dotted name: `neural.fixation`, `stimuli.shared`. There are 14 (`Capability::ALL`). It is computed from the data, never declared by hand. |
| <a id="card"></a>card | A dataset's identity, written once in code by its [adapter](#adapter): name, modality, paradigm, licence, access, citation, and what the source already did to the data. |
| <a id="content-id"></a>content id (`ContentId`) | The id of a text unit: a 64-bit hash of its level and its normalised text, never 0. The same sentence in two recordings, or in two datasets, has one id. |
| <a id="dataset-index"></a>dataset index | One artifact of kind `ir.dataset`, [pinned](#pin) as `dataset.<id>`: the [card](#card), every recording's key and identity, the [capabilities](#capability), the counts and all the texts. |
| <a id="event"></a>event | One thing that happened in a recording: a `sentence`, `word`, `fixation`, `word_onset` or `trial`. Events form a tree: a fixation's parent is a word, a word's parent is a sentence. |
| <a id="extent"></a>extent | Where one [event](#event) lies in one [stream](#stream): the [span](#span), the first sample and how many samples. Several extents of one event in a stream are read end to end. |
| <a id="feature"></a>feature | A number per [event](#event) that the source provides, such as `TRT` (total reading time: how long the eyes rested on a word in all). One 32-bit float column per feature, NaN where an event has none. |
| <a id="montage"></a>montage | The list of a [stream](#stream)'s channels in sample-column order, with their positions and where the positions come from. It is what lets one model read different caps (a cap is the net of electrodes worn on the head). |
| <a id="omission"></a>omission | Something in the source that was not lowered, counted and with its reason. THE-IR never drops data silently. |
| <a id="recording"></a>recording | One artifact of kind `ir.recording`: one subject, session, task and run. It holds [streams](#stream), [events](#event), [extents](#extent), [features](#feature) and texts. |
| <a id="requirement"></a>requirement | What an [experiment](#experiment) needs from a dataset: one [capability](#capability), or several joined by `\|` where any one will do (`neural.fixation\|neural.word_onset`). |
| <a id="span"></a>span | A run of samples recorded without a gap, inside one part. Its row holds the part, the first row, the number of rows, and the start time if the source gives it. |
| <a id="stream"></a>stream | One sampled signal of a recording: 32-bit floats, one row per moment, one column per channel, with its [montage](#montage) and rate. Kinds: `neural`, `gaze`, `audio`, `auxiliary`. |
| <a id="ir"></a>THE-IR | The intermediate representation: the one layout of NPY tables and JSON files that every dataset is turned into once. Everything after ingestion reads only this. |

## Adapters and ingestion

| Term | What it means |
| --- | --- |
| <a id="adapter"></a>adapter | The only code that knows one dataset's files. It gives the [card](#card), where to download, how the source splits into [units](#unit-source), an optional [native parse](#native-parse) and the [lowering](#lowering). One per dataset, in `the-data`. |
| <a id="engine"></a>engine | `the-ingest`: the code that runs any [adapter](#adapter) the same way. It downloads, parses and lowers units on all cores, keeps every stage as an artifact, checks [parity](#parity), indexes and pins. A source file gets no separate hashing pass ([single read](#single-read)). |
| <a id="independent-reader"></a>independent reader | A second, separate program that reads the same source file, so the [native parse](#native-parse) can be checked against it. For ZuCo: `tools/parity` (scipy for MAT v5, h5py for MAT v7.3). |
| <a id="l2"></a>L2 | ZuCo's [native artifact](#native-parse) (kind `zuco1.l2` or `zuco2.l2`): one [results file](#results-file) kept losslessly in a generic layout of NPY tables and compressed blocks. The code never spells the name out. |
| <a id="lowering"></a>lowering | Turning one [unit](#unit-source) (or its [native artifact](#native-parse)) into one THE-IR [recording](#recording), written with `RecordingWriter`. Each dataset is lowered once. |
| <a id="native-parse"></a><a id="native-artifact"></a>native parse, native artifact | The native parse is an optional first step for a hard source format. It makes a lossless copy of the source in a layout that is easy to read: the native artifact. One is kept per [unit](#unit-source), keyed by the source's bytes. Example: [L2](#l2). |
| <a id="parity"></a>parity | The check that a [native parse](#native-parse) agrees with an [independent reader](#independent-reader), digest against digest. Per unit it is `unchecked`, `pass` or `fail`. Each comparison's report is kept as an artifact of kind `ingest.parity`. |
| <a id="reference-digest"></a>reference digest | The digest the [independent reader](#independent-reader) wrote for one source file, kept in `res/parity/<id>` (or under `THE_PARITY`). |
| <a id="results-file"></a>results file | The file ZuCo publishes for one subject and one task: `results<SUBJECT>_<TASK>.mat`, such as `resultsZAB_SR.mat`. One results file is one [unit](#unit-source). |
| <a id="sentence-buffer"></a>sentence buffer | In a ZuCo file, the whole EEG of one sentence (`rawData`), stored once in `samples/eeg.npy`. A fixation segment found inside it is stored as a slice, not copied. |
| <a id="single-read"></a>single read | A source file gets no separate hashing pass: the pass that parses it also computes its [fingerprint](#fingerprint). A reader that jumps around the file ([HDF5](#hdf5)) may still read some bytes twice. The one case hashed without a parse is in [The ingest engine](data.md). |
| <a id="unit-source"></a>unit (of a source) | The files one recording is made from, usually one session of one subject (`resultsZAB_SR.mat`). Units run side by side, largest first. |
| <a id="verified"></a>verified (dataset) | True only when the adapter has an [independent reader](#independent-reader) and every unit passed [parity](#parity). Later phases refuse a source that is not verified. |

## Views

| Term | What it means |
| --- | --- |
| <a id="anchor-epoch"></a>anchor (of an epoch) | The [event](#event) kind whose [extents](#extent) make the epochs, such as `fixation`. |
| <a id="band-power"></a>band power | Each epoch's mean envelope (or its square) per channel and frequency band, from each whole span band-passed in the frequency domain. Stored once per frame as `view.band_power`. |
| <a id="fit-basis"></a>basis (of a fit) | What a [fitted transform](#fitted-transform) saw: `train_split` (training and validation epochs only), `enrollment` (the held-out subject's own epochs too, without labels) or `unsplit` (a [frame](#frame) outside any fold). A score made through the fit is reported on this [basis](#basis). |
| <a id="calibration"></a>calibration | A [role](#role-fold) in the [`enrollment`](#enrollment) protocol. A share of the held-out subject's stimuli is set aside to tune the model to that subject without using the texts (a label-free calibration). Those units are never scored. |
| <a id="containment"></a>containment | What to do with an [anchor](#anchor-epoch) whose samples lie outside its ancestors'. Example: a fixation stored in the next sentence's buffer. `exclude` leaves it out; `keep` keeps it and flags it. |
| <a id="enrollment"></a>`enrollment` | A [protocol](#protocol): leave one subject out, and give a share of that subject's stimuli, picked by the [seed](#seed), to [calibration](#calibration). |
| <a id="epoch"></a>epoch | The samples of one [stream](#stream) that belong to one [event](#event) (or to one parent's events). Kept as rows that point into THE-IR, never as a copy. |
| <a id="fitted-transform"></a>fitted transform | A transform whose numbers are learned from some epochs of a [frame](#frame), then applied when packing: a z-score or a Euclidean alignment, pooled or per subject. Stored once as `view.fit`; applied only in the frame it was fitted in. |
| <a id="fold"></a>fold | One round of a [split](#split): one subject is held out (plus one training task under [`transfer_task`](#transfer-task)). It records who validates and how many units each [role](#role-fold) has. |
| <a id="frame"></a>frame | A view's [epochs](#epoch) read one way (signal: kept channels, [reference](#reference), rate), optionally inside one [fold](#fold). Fits are made in a frame and batches packed from it. It stores nothing; its id names what it was derived from. |
| <a id="held-out-subject"></a>held-out subject | The subject a [fold](#fold) tests on. Their units are only ever test or calibration, never training or validation. |
| <a id="hold-out-groups"></a>`hold_out_groups` | A [protocol](#protocol): the [seed](#seed) deals the subjects into disjoint groups, and one model per group, trained and selected on none of its subjects, is tested on all of them. |
| <a id="hold-out-stimuli"></a>`hold_out_stimuli` | A [protocol](#protocol) with one fold: every subject trains, and one seeded share of the sentences is held out for every subject at once. It tests unseen stimuli, not unseen subjects. |
| <a id="loso-stimulus"></a>`loso_stimulus` | A [protocol](#protocol): as [LOSO](#loso), but tested only on a share of the held-out subject's stimuli, picked by the [seed](#seed). Training never sees those stimuli, nor their [near-duplicates](#near-duplicate). |
| <a id="mask"></a>mask | A fact per unit or per sample that says where data is. Three are kept apart: fixated (the unit has a fixation), has samples (the unit has an epoch) and NaN per sample. |
| <a id="nan-runs"></a>NaN runs | Where a stream's samples are NaN (not a number: no value), kept as runs of (first element, length). An element is one value of one channel, not a whole sample row. Found once by reading each part front to back. |
| <a id="near-duplicate"></a>near-duplicate | Two stimuli whose word sets overlap by at least 4/5 (`NEAR_DUPLICATE`: shared words divided by all words of both). Where a protocol holds a stimulus out, its near-duplicates go with it. |
| <a id="packed-batch"></a>packed batch | Several epochs' samples laid end to end with no padding, with offsets and what each epoch is (subject, unit, stimulus, text, role). Reused from step to step. |
| <a id="policy"></a>policy (segment policy) | What to keep when several [anchors](#anchor-epoch) share a parent, such as a word fixated three times. `all`: every one. `first`: the first. `largest`: the one with the most rows. `concat`: all of them, end to end, as one epoch. |
| <a id="protocol"></a>protocol | A way to split one dataset into [folds](#fold): `loso`, `loso_stimulus`, `transfer_task`, `enrollment` or `hold_out_groups`. Each holds one subject out per fold, except `hold_out_groups`, which holds out a group. The experiment catalogue uses the word more widely: see the other sense. |
| <a id="reading-unit"></a>reading unit | The event kind a [split](#split) gives roles to, chosen by the caller: a sentence or a trial. |
| <a id="reference"></a>reference (re-referencing) | What each sample row is measured against. `native` keeps the dataset's own; `average` subtracts the mean of the good kept channels; a channel's name subtracts that channel. |
| <a id="resampling"></a>resampling | A recording's stream turned into another rate by a whole-number ratio, span by span, with the filter SciPy's `resample_poly` uses by default. Stored once per (recording, stream, ratio) as `view.resampled`. |
| <a id="role-fold"></a>role (in a fold) | What a unit does in a [fold](#fold): `train`, `validation` (two named training subjects, used to pick the model), `test` (the held-out subject) or `calibration`. |
| <a id="seed"></a>seed | A number that fixes every random choice of a [split](#split), so the same seed always gives the same split. |
| <a id="split"></a>split | Which [reading units](#reading-unit) train, validate, test or calibrate in each [fold](#fold). A `Split` spec is a [protocol](#protocol), a unit kind and a [seed](#seed). |
| <a id="stimulus"></a>stimulus | A distinct text among the units of a split: one [content id](#content-id). |
| <a id="transfer-task"></a>`transfer_task` | A [protocol](#protocol): one model per training task, tested on a held-out subject's units of every task. |
| <a id="view"></a>view | Something computed over THE-IR, for any dataset. Most views keep rows that point at samples, not the samples: a small artifact keyed by its spec and inputs. A `View` value is one dataset narrowed to some tasks. |
| <a id="window"></a>window | Which rows an [anchor](#anchor-epoch) gives. `extent`: its own [extent](#extent), of any length. `onset`: a fixed time window around its first row (it may start before it). A window that leaves its [span](#span) is refused and counted. |

## Evaluation and later phases

| Term | What it means |
| --- | --- |
| <a id="arm"></a>arm | One variant of an [experiment](#experiment)'s recipe: the base recipe with a `set` of dotted paths applied, such as `loss.band = 2`. Every arm runs on every fold and seed of the [run matrix](#run). An arm keeps its colour on every page of the [dashboard](training.md). |
| <a id="basis"></a>basis | What a number was measured on: the dataset, the [gallery](#gallery) and its key, the [positives](#positives), the [query](#queries) counts, the denominator (the scored queries), the candidates per query and the fit. Two numbers compare only on the same basis. Every [metric](#metric-with-basis) carries its basis. |
| <a id="bits-lower-bound"></a>bits lower bound | A lower confidence bound on how many bits the first positive's rank carries, `log2 N - H(R)`, over held-out subjects as clusters scored by one model that saw none of them, on one gallery of `N` candidates. It is refused when the subjects' models differ, `N` varies or there is one cluster. |
| <a id="bootstrap"></a>bootstrap and permutation statistics | Two ways to tell how sure a score is, by computing it again many times: on resampled queries (bootstrap, which gives an interval) or on shuffled data (permutation, which gives a p-value). Both use a counter-based random generator, so they give the same numbers on any number of threads. |
| <a id="chance-level"></a>chance level | The score plain guessing would get. Each [query](#queries) has its own: on a text [gallery](#gallery), from its number of candidates and [positives](#positives); on a reader gallery, the mean of its own scores' hits over the stimuli read by the same other subjects. A metric's chance level is the mean over its queries. For [Top-1](#top-1) on a full text gallery it is one divided by gallery size. |
| <a id="clears-a-floor"></a>clears a floor | A score clears a [floor](#floor) when the paired bootstrap interval of the per-query difference (score minus floor) lies wholly above 0. A scorecard lists every floor cleared and every floor not cleared. |
| <a id="experiment"></a>experiment | A recipe for a study. It says what it needs as [capabilities](#capability) (`requires`), so it can run on any dataset that has them. It also lists the protocols it is scored under and the datasets it is scheduled on. |
| <a id="fit-honesty"></a>fit honesty | The rule that a fit never sees a scored query, and a train-split fit never sees the held-out subject. A scoring given such rows returns `FitSawQueries`. |
| <a id="floor"></a>floor (brain-free floor) | A score made without the brain signal (from length, sub-word pieces or gaze), on the same [basis](#basis) as the model's score: the same queries, candidates and positives. The model must beat it. See [clears a floor](#clears-a-floor). |
| <a id="gallery"></a>gallery | The set of candidates a [query](#queries) is matched against. There are four kinds. It has a key. An evidence record names it (`gallery`) and gives its size (`gallery_size`). |
| <a id="vocabulary-gallery"></a>vocabulary gallery (`vocab:K`) | A word [gallery](#gallery) of the `K` most frequent training words. A query whose word is not among them is not scored; its share is reported. |
| <a id="balanced-top-k"></a>balanced top-k | Top-k averaged per word first, then over words, so frequent words do not dominate. Its chance is `k / K`, and a ranking by frequency alone scores at chance. |
| <a id="gallery-only-reading"></a>gallery-only reading | Under [`loso_stimulus`](#loso-stimulus), a training subject's reading of a held-out stimulus. Training never reads it, so a reader [gallery](#gallery) keeps it as a candidate: it is the positive of the held-out subject's reading of the same stimulus. `--gallery-readings off` (and the Scores tab's switch) shows the score without them, which is empty when no query keeps a positive. |
| <a id="length-bin"></a>length bin | One cell of a fixed partition of lengths into bins of `2 tol + 1` words, never centred on the query, which is what a banded [gallery](#gallery) keeps of each query's candidates. |
| <a id="metric-with-basis"></a>metric (with basis) | One number of one scoring that never travels alone: its value, bootstrap interval, [chance level](#chance-level), binomial p-value, [basis](#basis) and every [floor](#floor). Printing it prints all of them. |
| <a id="model-selection"></a>model selection | Picking which state of a run to keep. It reads named validation subjects, never the held-out subject: the guard is a type. [Model selection](training.md) has the rule. |
| <a id="position-locked"></a>stimulus-and-position-locked | Said of a reader [basis](#basis) when every query meets a [positive](#positives), and no other candidate, at its own task and presentation position, so the position [floor](#floor) finds every positive and the number cannot tell the stimulus from its place in the session. |
| <a id="positives"></a>positives | The [gallery](#gallery) items that count as a right answer for a query: the other readers of the same stimulus, or the one text. |
| <a id="queries"></a>queries (query set) | The items that are scored. A [Top-1](#top-1) rate is hits divided by queries. |
| <a id="retrieval"></a>retrieval | Ranking the candidates of a [gallery](#gallery) for each [query](#queries), to see where the right ones land. [Top-1](#top-1) is a retrieval score. Also a kind of evidence record. It must give its gallery size, queries, positives and chance level, or say which are unrecorded. |
| <a id="run"></a>run, run matrix | A run is one training of one [recipe](#training-recipe) at one place in the matrix: an arm, a fold, a seed. Its result is the [record](#record), an artifact named by the [run key](#run-key). The run matrix is every arm x fold x seed of a [plan](#plan). [Runs](training.md) says what one is on disk. |
| <a id="scorecard"></a>scorecard | The [metrics](#metric-with-basis) of one scoring (top-1, top-5, top-10, MRR, rank percentile), with each query's own numbers kept for paired comparisons. |
| <a id="subject-sign-flip"></a>whole-subject sign flip | A test of whether held-out subjects' embeddings of the same stimuli share a mean: it flips each subject's whole block and enumerates every pattern exactly up to 20 subjects. A brain-free floor that does not reject is necessary, never sufficient, for reading a rejection as about brains. |
| <a id="text-target"></a>text target | The unit-length vector a reading is trained towards: one per text, made once by a frozen text encoder. Its level is `sentence` for a sentence unit and `label` for a trial's class label. |
| <a id="thought-encoder"></a>thought encoder | The model that turns brain windows aligned to words into one thought embedding per reading: a harmonic montage basis, a temporal stack per window and a word stack per reading. It is implemented in `the-nn`. |
| <a id="top-1"></a>Top-1 | A [retrieval](#retrieval) score: the share of [queries](#queries) whose best match in the [gallery](#gallery) is a right one (hits divided by queries). |
| <a id="verdict"></a>Verdict | The evaluation crate: [metrics](#metric-with-basis) that always carry their [basis](#basis) and [chance level](#chance-level), brain-free [floors](#floor), and statistics. It scores embeddings from any source. |

## Training, runs and the dashboard

| Term | What it means |
| --- | --- |
| <a id="attempt"></a>attempt | One start of a run. Every start joins the run's [chain](#chain) as a numbered attempt: it restores the newest [state](#state) that verifies, writes a `resume` line and seals after the head. A run that stops and starts again has two. |
| <a id="bill-of-inputs"></a>bill of inputs | The list of every artifact a run reads, in the order it reads them, each with its key, its content hash and how the [run key](#run-key) names it: by content when the input is exact, by key when it is not (the text targets). It is the artifact `train.inputs`. |
| <a id="chain"></a>chain | A run's [segments](#segment-run) in order. Each segment's key is a function of the run, its ordinal and the segment before it, so the chain is walked by key alone, with no pin and no claim. |
| <a id="demo-workspace"></a>demo workspace | A small [workspace](#workspace) of synthetic data in which the ordinary commands work with no download: a catalogue with the experiments `demo` and `demo-trials`, two recipes, a model registry with a tiny text encoder, and a store holding two synthetic datasets. `cargo run -p the --example demo_workspace -- res/demo` writes it; Python writes it with `the.demo_workspace`. [First run](guide.md) uses it. |
| <a id="job"></a>job | One command the [dashboard](training.md#running-work-from-the-page) runs for you: a `the …` child process it starts from a form, with its state (`queued`, `running`, `paused`, `succeeded`, `failed`, `cancelled`), its log and, for training, its run. A job is not stored; the run it makes is. |
| <a id="journal"></a>journal | A run's events since the last segment, appended one whole line at a time to the live folder. A segment closes a stretch of it. A full queue blocks the emitter; it never drops an event (device samples are dropped and counted). |
| <a id="lost-work"></a>lost work | Updates that an attempt did again. After a crash the next attempt restores an older state and redoes the updates since. The first attempt's lines for them stay in the log, marked `lost`, and the dashboard draws them as a faint dashed ghost. The record counts `lost_units`. |
| <a id="numerics-epoch"></a>numerics epoch | The generation of Burn and CubeCL numerics a trained artifact belongs to. It keys every run, state and segment, instead of the lock file, so a patch release moves nothing. A minor release of Burn or CubeCL bumps it by hand, and every run key moves. A run started under another epoch is listed as `foreign`. |
| <a id="parked"></a>parked | The state of a paused run: it finished its update, published a state and a segment, and waits in `Control::park` with its process and device memory kept, until a Resume or a Stop. |
| <a id="training-part"></a>part (of a recipe) | One kind in one [slot](#slot-recipe): a typed table with defaults, a version and the dataset capabilities it needs, listed by `the parts ls`. Changing a part's version moves every run key that reads it. |
| <a id="plan"></a>plan | One experiment on one dataset under one protocol, expanded into every run (arm x fold x seed) with its spec, key and bill of inputs, and published as the artifact `train.plan`, pinned as `plan.<experiment>.<dataset>.<protocol>`. Planning builds or finds every run's inputs; nothing trains. |
| <a id="training-recipe"></a>recipe (training) | The typed value of a recipe file: one part for each slot, a few keyed plain fields and the unkeyed `[exec]`. Its key is taken on the typed value, so spelling does not matter. Not the store's [recipe](#recipe). |
| <a id="record"></a>record | The artifact `train.run` of a finished run: its card and the selected weights. It is published once, the first copy winning, and a record that exists makes the run a hit. |
| <a id="report"></a>report | The held-out evaluation of a finished run: Verdict's scorecards for every gallery of `eval`, with every default floor and the probes, made once from the selected weights. It is the artifact `train.report`, and no held-out number is anywhere else. |
| <a id="run-key"></a>run key | The hash that names a run: its keyed recipe and parts, its place in the matrix, the text encoder's spec, each input by content or by key, and the [numerics epoch](#numerics-epoch). `[exec]` and the machine are never in it. The first 16 hex digits are its id. |
| <a id="score-bar"></a>score bar | The dashboard component a score is drawn with. Its input is one whole Verdict [metric](#metric-with-basis); it refuses to draw without basis, chance or floors. [The score bar](training.md) has its anatomy. |
| <a id="scratch-recipe"></a>scratch recipe | A recipe outside the catalogue. It runs only with `--scratch`; its card and every number made from it carry `scratch: true`, and no matrix or summary takes it. |
| <a id="segment-run"></a>segment (of a run) | The commit record of a run: it closes one stretch of the [journal](#journal), names the [state](#state) published just before it and the segment before it. Segments form the [chain](#chain). |
| <a id="slot-recipe"></a>slot (of a recipe) | One decision of a [training recipe](#training-recipe), filled by one [part](#training-part): `program`, `view`, `fit`, `model`, `text`, `sampler`, `loss`, `optim`, `schedule`, `select`, `eval`. |
| <a id="stale-run"></a>stale (run) | A run whose lock is free and which neither stopped, finished nor failed: its trainer crashed. It resumes from its last segment, as a stopped run does. |
| <a id="state"></a>state | What a run publishes to continue or to keep: a full state (model, optimiser and cursor) or a weights state (the model alone, for a best). A state is found only through the segment that names it. Also the word for a run's condition (`running`, `paused`, `stopped`, ...), which [Runs](training.md) lists. |
| <a id="tail"></a>tail (of a matrix slot) | What follows a trained run in a matrix slot: it scores the run on its held-out subject, drains its uploads and gives back its claim. It is a thread of its own per slot, one job deep, so the slot can start the next run meanwhile; when overlap is off, or the slot runs on a rayon worker, the slot does it itself, in order. `crates/the-train/src/matrix/work/tail.rs`. |
| <a id="windowed-model"></a>windowed model | The second model kind (`model.kind = "windowed"`): one tensor of `T` samples per word slot with unmasked zero padding, attention across the electrodes and a conformer over time, then the encoder's word stack, pool and head. [The windowed model](training.md). |

## Concurrency

| Term | What it means |
| --- | --- |
| <a id="async-runtime"></a>async runtime | The one tokio runtime of the process, built on first use (`THE_IO_WORKERS` workers, 2 by default) and built again in a forked child. Sockets and timers run on it; nothing else builds a runtime. |
| <a id="awaitable"></a>awaitable | A call of [`the.aio`](#the-aio): it takes the sync call's arguments, gives its result and holds no thread while it waits. |
| <a id="lane"></a>lane | One of the store's two bounded pools for blocking file work: the leaf lane and the call lane. |
| <a id="the-aio"></a>`the.aio` | The Python module of [awaitable](#awaitable) forms of every long call, generated from one Rust list so its names cannot drift. |

## Benchmarks

| Term | What it means |
| --- | --- |
| <a id="ops"></a>ops | The exact count a benchmark row carries beside its time, such as tier calls or requests. It is a count, never a timing, and shows as the `ops` column when a row has one. |
| <a id="suite"></a>suite | The benchmarks of one area, run together and printed as one table. There are seven: `store`, `formats`, `ir`, `ingest`, `data`, `view` and `corpus`. |

## Testing and CI

| Term | What it means |
| --- | --- |
| <a id="testguard"></a>testguard | A runner for the workspace's test binaries: it measures each one's peak memory and time, runs several at once only while their budgets fit the machine, and skips those in the result cache. |

## File formats

| Term | What it means |
| --- | --- |
| <a id="hdf5"></a>HDF5 | A general file format for arrays. A MATLAB `-v7.3` file is HDF5. The project reads the part MATLAB writes with its own reader (`the_adapter::hdf5`), with no C library. |
| <a id="mat-v5"></a>MAT v5 | The MATLAB file format written by `-v5`, `-v6` and `-v7`. ZuCo 1.0's results files use it. Read by `the_adapter::mat`. |
| <a id="mat-v73"></a>MAT v7.3 | The MATLAB file format written by `-v7.3`: an [HDF5](#hdf5) file behind a MATLAB text header. ZuCo 2.0's results files use it. Read by `the_adapter::mat73`. |

## Notebooks

| Term | What it means |
| --- | --- |
| <a id="bootstrap-cell"></a>bootstrap cell | The second cell of every Python notebook, the same text in all of them, first line `# the:bootstrap`. It finds the [workspace](#workspace) from any folder; on Colab, with none, it unpacks a [source bundle](#source-bundle) or clones the repository. Then it imports the host package and prints the workspace and its commit or tree id. `nb.py stamp` writes it. |
| <a id="notebook-bridge"></a>bridge (notebooks) | The part of the notebook [host](#notebook-host) that sends each cell to the kernel that runs it: plain cells to the [Python child](#python-child); the bootstrap, any cell naming `the_colab`, and magics such as `%%bash` and `%%host` to the host. In explicit mode only `%%the` cells leave the host. Not Telepath's bridge. |
| <a id="evcxr"></a>evcxr | A Rust kernel for Jupyter (`evcxr_jupyter`). It runs the cells of the project's [Rust kernel](#rust-kernel): it builds each cell as a small library and shows the cell's last expression. Variables live across cells until the cell's process ends. |
| <a id="falsification-predicate"></a>falsification predicate | One of four rules, fixed in code before any real run, that say what would count against the claim: (a) clears chance, (b) clears every required [floor](#floor), (c) `base` against the fixed-length arm, (d) the length probe. Each takes one value per planned [fold](#fold) and ends `holds`, `fails`, `not shown` or `not evaluable`. |
| <a id="helper-crate"></a>helper crate (`the-notebook`) | The small, non-generic Rust crate that the cells of a Rust notebook build on, imported as `nb`: the session's context, plans, runs, figures, display and the status strip. It re-exports the [facade](#facade) and has its own cargo workspace and lock. |
| <a id="notebook-host"></a>host (notebooks) | The kernel a Python notebook was opened with (on Colab, Colab's own Python). It runs the bootstrap and setup cells and the shell magics, and it starts the [Python child](#python-child). It imports only `the_colab`. A Rust notebook has no host. Not the [host](#host) of the library crates. |
| <a id="percent-text"></a>percent text | The text form a Python notebook is edited in: a jupytext percent script, where `# %%` starts a code cell and `# %% [markdown]` a markdown cell. `nb.py to-text` writes it and `nb.py from-text` reads it back into a stamped notebook. |
| <a id="python-child"></a>Python child | The Python 3.14 kernel that imports `the` and `the_notebook` and runs a Python notebook's plain cells. The [host](#notebook-host) starts it when it cannot import `the` itself. |
| <a id="results-bundle"></a>results bundle | The folder an experiment notebook exports for a plan: `manifest.json` (plan and run keys, commit or tree id, closure, device, status, each file's size and SHA-256), per-run cards, reports, exports and held-out embeddings, and the resource ledgers. An export of the store, not a cache; it is read with no store, wheel or dataset. |
| <a id="runtime-card"></a>runtime card | The table the [setup cell](#setup-cell) prints: the machine, the source (commit or tree id), the device, the product key and where each product came from, the package, the store and the tier with their artifact counts, and the session id. |
| <a id="rust-kernel"></a>Rust kernel (`the-rust`) | The Jupyter kernel a Rust notebook runs on, shown as **Rust (the)**: [evcxr](#evcxr) with the [helper crate](#helper-crate) and the [facade](#facade) already built. `notebooks/kernel/setup.sh` builds and registers it, once per machine. No Python runs in it, and it has never run on Colab. |
| <a id="setup-cell"></a>setup cell | The third cell of every Python notebook: a Colab form and one `the_colab.setup(...)` call. It makes the session, finds or builds the products, starts the [Python child](#python-child), prints the [runtime card](#runtime-card) and runs the bridge's self-test. |
| <a id="source-bundle"></a>source bundle | A `.tar.gz` of the workspace's source: every file git does not ignore, plus `MANIFEST.json`, with no `.git` and no `res/`. `nb.py bundle-source` writes it; on Colab the [bootstrap cell](#bootstrap-cell) unpacks the one the `THE_SOURCE` secret names. |
| <a id="status-strip"></a>status strip | The line every notebook result carries, saying what the machinery behind it has not yet proven: the device (or `none used`), the text model's parity, and the scratch and fixture marks. |
