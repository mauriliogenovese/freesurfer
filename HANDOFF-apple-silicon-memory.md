# Handoff: consumo di RAM di synthmorph/synthseg su Apple Silicon

Branch: `claude/focused-mendel-kbw0mt` (repo `mauriliogenovese/freesurfer`).
Stato: **causa individuata, fix applicati sul branch e verificati tool per tool su FreeSurfer 8.2.0** (vedi "Verifica per tool su FreeSurfer 8.2.0" in fondo). Su Metal molti tool TF producono anche **output sbagliati**, non solo più memoria.

## TL;DR

- L'fspython ufficiale di **FreeSurfer 8.1.0 per darwin_arm64** include `tensorflow-macos==2.13.0` **e `tensorflow-metal==1.0.1`**. TensorFlow quindi registra una GPU Metal e ci mette sopra il modello, anche sui Mac M1 virtualizzati dei runner GitHub.
- Su GPU Metal il consumo di memoria è circa **2x** quello su CPU (rigid/affine di synthmorph), e i modelli grandi (synthmorph `joint`, synthseg su 256³) vanno in **OOM sulla GPU**: `ResourceExhaustedError: OOM when allocating tensor ... on device:GPU:0 by allocator Simple allocator`.
- Su arm64, **nascondendo la GPU a TensorFlow** con `tf.config.set_visible_devices([], 'GPU')` prima di eseguire lo script, il consumo diventa **identico a quello del Mac Intel** e tutte le run arrivano in fondo.
- Le opzioni esistenti per "non usare la GPU" **non funzionano con Metal**, perché toccano solo `CUDA_VISIBLE_DEVICES`, che il plugin Metal ignora:
  - `mri_synthmorph`: senza `-g` dovrebbe girare su CPU (`mri_synthmorph/mri_synthmorph`, setup TF intorno alla riga 391: `os.environ['CUDA_VISIBLE_DEVICES'] = gpu if arg.gpu else ''`);
  - `mri_synthseg`: `--cpu` imposta solo `os.environ['CUDA_VISIBLE_DEVICES'] = '-1'` (`mri_synthseg/mri_synthseg`, intorno alla riga 168). Misurato: con `--cpu` va comunque in OOM sulla GPU.

## Misure principali

Input: `subjects/fsaverage/mri/T1.mgz` (256³, 1 mm). Per synthmorph il fixed è `average/mni305.cor.mgz`.
"footprint" = `peak memory footprint` da `/usr/bin/time -l` (macOS), "RSS" = max RSS. Su Metal la memoria GPU **non compare nell'RSS**, quindi su macOS conta il footprint.

Runner: Linux `ubuntu-latest` (4 vCPU, 16 GB), `macos-15-intel` (i7-8700B, 4 core, 14 GB), `macos-15` arm64 (M1 virtuale, 3 core, 7 GB).

### synthmorph (thread di default)

| piattaforma | rigid | affine | joint |
|---|---|---|---|
| Linux x86_64 (CPU) | RSS 9,3 GB | RSS 9,3 GB | RSS 14,9 GB, ok |
| Mac Intel (CPU) | footprint 4,5 GB | 4,5 GB | 12,3 GB, ok |
| **arm64 come installato (Metal)** | **9,1-9,5 GB** (RSS 2,5 GB) | **9,1-9,5 GB** | **≥17,3-18,3 GB, OOM sulla GPU** (3 run) |
| **arm64 GPU nascosta** | **4,6 GB** | **4,6 GB** | **12,3 GB, ok** (47 min, in swap) |

Errore joint su Metal: `OOM when allocating tensor with shape[1,128,128,128,512] ... on device:GPU:0 by allocator Simple allocator`, nel layer `concatenate_4`.

### synthseg (`--threads 1`, il default)

| piattaforma / modalità | default | `--parc --robust` |
|---|---|---|
| Mac Intel (CPU) | footprint 11,7 GB, ok | 13,8 GB, ok |
| Linux (CPU), con `TF_MKL_ALLOC_MAX_BYTES` alzato | RSS 15,1 GB, ok | 15,2 GB, ok |
| **arm64 come installato (Metal)** | **OOM sulla GPU** | **OOM sulla GPU** |
| **arm64 con `--cpu`** | **OOM sulla GPU** (lo stesso errore) | **OOM sulla GPU** |
| **arm64 GPU nascosta** | **11,8 GB, ok** | **13,8 GB, ok** |

Errore: `OOM when allocating tensor with shape[1,256,256,256,72] ... on device:GPU:0 by allocator Simple allocator`.

Tutti i dati grezzi sono in `ci-results/synthmorph-mem/` (tabella in `README.md`; per ogni run e variante ci sono `result.csv`, `<case>.time.txt`, `<case>.samples.csv`, `tf-info.txt` e `pip-freeze.txt`).

## Prove fatte e cosa è emerso

1. **Ambienti riprodotti**: non ho usato venv ricostruiti dai requirements del repo, ma l'**fspython dei pacchetti ufficiali 8.1.0**. Sul runner scarico il pkg (11 GB), lo espando con `pkgutil --expand-full` e copio solo fspython, i pesi e gli script.
   - Nota: `python/requirements-build.darwin_arm64-py39.txt` (con TF 2.19 e metal 1.2.0) **non** corrisponde al pacchetto distribuito, che usa py3.8, TF 2.13 e metal 1.0.1. Inoltre `python/CMakeLists.txt` su `APPLE_ARM64` punta a `requirements-build.arm_x86_64-py39.txt`, un file che non esiste.
2. **arm64 nativo**: riprodotto 3 volte. Footprint 2x e OOM su joint.
3. **Intel-in-arm (Rosetta)**: **non fattibile** con l'fspython ufficiale. TF x86_64 si chiude all'import con `The TensorFlow library was compiled to use AVX instructions, but these aren't available on your machine`. `ROSETTA_ADVERTISE_AVX=1` non ha effetto sull'M1 virtuale (`hw.optional.avx1_0` resta 0).
4. **GPU on/off sullo stesso runner arm64**: decisivo. La GPU è stata nascosta senza modificare FreeSurfer, con un launcher (`.github/synthmorph-mem/run.sh`, `SM_HIDE_GPU=1`):
   ```python
   import sys, runpy
   import tensorflow as tf
   tf.config.set_visible_devices([], 'GPU')
   sys.argv = sys.argv[1:]
   runpy.run_path(sys.argv[0], run_name='__main__')
   ```
   eseguito come `fspython hide_gpu.py $FREESURFER_HOME/python/scripts/mri_synthmorph register ...`. Verificato che i dispositivi visibili siano solo `CPU:0`.
5. **synthseg**: stesso risultato. Inoltre confermato che `--cpu` non basta.
6. **Linux synthseg in OOM "stock"**: non c'entra con Apple. L'allocatore CPU oneDNN (`mklcpu`) si limita alla RAM fisica e non usa la swap. Con `TF_MKL_ALLOC_MAX_BYTES=68719476736` e 24 GB di swap arriva in fondo.
7. **Non fatto**: il test a parità di core (1 thread su tutte e 3 le piattaforme, con `-j 1` più `OMP/TF/VECLIB_MAXIMUM_THREADS/...`). Lo script lo supporta (`SM_THREADS=1`, con campionamento di %CPU e thread), ma non è stato lanciato: non serviva più, visto che il confronto GPU on/off ha già isolato la causa.

## Fix proposto (da fare)

Opzione consigliata, circoscritta e coerente con le opzioni esistenti:

1. **`mri_synthmorph`**: quando `-g` non è passato, nascondere **tutte** le GPU a TF, non solo quelle CUDA. Ad esempio in `mri_synthmorph/synthmorph/registration.py`, all'inizio di `register()` (prima di qualsiasi operazione TF, insieme al threading):
   ```python
   if not arg.gpu:
       tf.config.set_visible_devices([], 'GPU')
   ```
   e aggiornare l'help di `-g` in `mri_synthmorph/mri_synthmorph`. Così synthmorph torna CPU di default come già documentato, e chi vuole Metal usa `-g`.
2. **`mri_synthseg`**: in `mri_synthseg/mri_synthseg`, dentro `if args.cpu:`, aggiungere `tf.config.set_visible_devices([], 'GPU')` (TF è già importato a livello di modulo; va fatto prima di caricare il modello). Nota: synthseg su Mac resterebbe su GPU **di default**. Valutare se invertire il default su darwin_arm64 o documentarlo.
3. Da valutare a parte: altri tool TF (synthstrip? synthsr, ecc.) e una soluzione a livello di ambiente, cioè togliere `tensorflow-metal` dall'fspython darwin_arm64 oppure disabilitarlo all'avvio di fspython. È più ampia e tocca anche i tool che traggono vantaggio da Metal.

Attenzione: `-hidemetal` come nome di opzione non va bene, perché argparse lo leggerebbe come `-h` più altro (lo script usa flag a una lettera combinabili). Se serve un'opzione nuova, usare `--no-metal`.

## Come verificare il fix in CI

Il workflow `.github/workflows/synthmorph-mem.yml` con lo script `.github/synthmorph-mem/run.sh`:
- parte al push sul branch quando cambiano i file in `.github/synthmorph-mem/**` o il workflow; si avvia anche a mano con `workflow_dispatch` (input `fs_version`, `models`, `variants`);
- le varianti da eseguire sono in `.github/synthmorph-mem/variants.txt` e le definizioni in `matrix.json` (label, runner, pacchetto, `tool`, `cases`, `hide_gpu`, seconda variante sullo stesso runner con `label2`/`cases2`);
- ogni job committa i risultati in `ci-results/synthmorph-mem/run-<id>-<attempt>/` sul branch, quindi basta un `git pull`. L'API Actions non è accessibile dalla sessione cloud;
- il sottoinsieme di FreeSurfer (fspython più pesi, circa 6,5 GB) è in cache per architettura (chiave `fs-subset-8.1.0-<arch>-v2`). Con il limite di 10 GB della cache, spesso viene comunque riscaricato (5 min di download e circa 3-10 min di espansione).

Per testare il fix: aggiungere a `run.sh` un'opzione che sovrascriva `python/scripts/mri_synthmorph` / `python/packages/synthmorph/registration.py` / il codice di synthseg (il wrapper `python/scripts/mri_synthseg` fa `from fspylegacy.synthseg import main`; nel sorgente `python/fspylegacy/synthseg.py` è un symlink a `mri_synthseg/mri_synthseg`, nell'installazione va cercato sotto `python/packages/fspylegacy/`) nell'albero estratto con le versioni del branch, poi eseguire su arm64:
- synthmorph `joint` senza `-g` → deve finire con footprint ≈ 12,3 GB; con `-g` → comportamento Metal attuale;
- synthseg `--cpu` → deve finire con footprint ≈ 11,8 GB.

## Problemi pratici incontrati

- **I runner macOS arm64 gratuiti sono scarsi**: molti job sono stati cancellati con "The job was not acquired by Runner of type hosted even after multiple attempts" dopo 15 minuti di coda. Va meglio chiedere lo stesso job su due label (`macos-15` e `macos-26`, già in `matrix.json`) e riprovare più tardi; la sera e la mattina presto è andata meglio. `macos-14` non è più supportata.
- La cancellazione automatica delle run precedenti (concurrency) è stata **tolta**: un push non cancella più le run in corso. Per non sprecare runner, cancellare a mano le run vecchie dalla UI.
- I job arm64 hanno 7 GB di RAM: le run CPU di joint/synthseg vanno pesantemente in swap (fino a circa 47 min), quindi `timeout-minutes: 120`.

## Aggiornamento: mri_synthstrip (PyTorch)

Misure in `ci-results/synthmorph-mem/README.md` (sezioni "mri_synthstrip" e "Conv3d probe"); run 50045869338 e 50074999257.

- Synthstrip usa PyTorch e su CPU rispetta `torch.device('cpu')`: **Metal non c'entra**.
- Linux e Intel macOS: circa 7,5 GB e circa 30-60 s. **Su arm64 non finisce**: footprint 44-46 GB, processo ucciso dopo 16-28 min (confermato su macos-15 e macos-26). MPS: `Conv3D is not supported on MPS` (torch 2.1.2).
- **Causa confermata**: le wheel PyTorch per macOS arm64 non hanno oneDNN (`mkldnn available False`, sia nel 2.1.2 dell'fspython sia nell'ultimo 2.15.0). `conv3d` su CPU usa quindi `slow_conv3d` con un buffer vol2col da 27·cin·N³·4 B (circa 29 GB per una conv 16→16 a 256³). Su x86 con oneDNN disattivato si riproduce esattamente lo stesso picco. Né `channels_last_3d` né aggiornare torch aiutano.
- **Fix fatto** (commit 366c84e236, `conv3d_slabs` in `mri_synthstrip/mri_synthstrip`): su CPU senza oneDNN ogni conv 3x3x3 viene calcolata a fette lungo la profondità con 1 voxel di halo, con un buffer di circa 1 GiB al massimo. Negli altri casi il percorso è invariato. Verifica (run 50153301281, dettagli nel README):
  - Linux: identico bit a bit all'originale sia sulla singola conv sia sul modello intero a 192³ con `-t 1` senza oneDNN.
  - arm64 a 256³: maschera identica a quella dell'originale su Linux. Su Accelerate la singola conv differisce di ≤1,9e-6, a livello di arrotondamento.
  - arm64 a 256³: **436 s e footprint 6,4 GB**, contro 44-46 GB e processo ucciso prima.
  - Linux senza oneDNN a 192³: 70 s e 3,1 GB contro 766 s e oltre 15 GB.
- Da fare eventualmente: un test vero su un Mac M-series fisico; confronto con l'originale su arm64 su una macchina con molta RAM; decidere se proporre il fix upstream.
- Note pratiche: `probe.sh` / `conv3d_probe.py` misurano una singola conv. I due job arm64 con la stessa label andavano in conflitto al commit dei risultati: corretto in b5314e8f62 (una cartella per variante). Il torch recente da PyPI rifiuta la GPU paravirtuale dei runner, quindi MPS con torch nuovo non è testabile in CI. surfa 0.6.3 non funziona con numpy 2.x.

## Aggiornamento: altri tool di FreeSurfer con gli stessi problemi (analisi del codice)

**Stato: solo analisi statica del sorgente, nessuna misura.** Le stime di memoria usano la formula già verificata per synthstrip (buffer vol2col di `slow_conv3d` = 27 · canali in ingresso · voxel · 4 B) e vanno confermate in CI. I due problemi sono indipendenti:

- **A. TensorFlow + Metal**: `tensorflow-metal` registra la GPU e le opzioni "CPU" dei tool toccano solo `CUDA_VISIBLE_DEVICES`, che Metal ignora (come synthmorph/synthseg).
- **B. PyTorch senza oneDNN**: su macOS arm64 `conv3d` su CPU usa `slow_conv3d` e alloca il buffer vol2col completo (come synthstrip). Nessun tool PyTorch di FS usa MPS (scelgono solo `cuda` o `cpu`), quindi su Mac girano tutti su CPU e quindi su questo percorso.

### A. Tool TensorFlow che su arm64 finiscono su Metal

| tool | controllo GPU nel codice | input della rete | rischio |
|---|---|---|---|
| `mri_synthsr`, `mri_synthsr_hyperfine` (`mri_synthsr/`) | `--cpu` → solo `CUDA_VISIBLE_DEVICES='-1'` (riga ~74); default GPU | volume intero a 1 mm, UNet 24 feature, 5 livelli (come synthseg) | **alto** (stesso schema di synthseg, che va in OOM) |
| `mri_synth_surf.py` (`recon_all_clinical/python/`) | `--cpu` → solo CUDA (riga ~67) | volume intero, UNet 24 feature, `feat_mult=2` | **alto** |
| `mri_easyreg`, `mri_easyatlas` (`mri_easyreg/`) | `CUDA_VISIBLE_DEVICES='-1'` **fisso** all'import (riga 13): il tool vuole girare *sempre* su CPU, ma su Mac usa Metal | segmentazione tipo SynthSeg su volume intero (`min_pad=128`) + registrazione voxelmorph con 256 feature | **alto** |
| `mri_segment_hypothalamic_subunits` | `--cpu` → solo CUDA (riga ~98) | crop 184³ di default, UNet 24 feature | medio |
| `mri_sclimbic_seg` | `--cuda-device`; senza, imposta solo `CUDA_VISIBLE_DEVICES='-1'` (righe 141-150) | 160³ (`--fov`) | medio |
| `mri_segment_thalamic_nuclei_dti_cnn` | `--cpu` → solo CUDA (riga ~89) | crop 128³ | basso-medio |
| `mris_register_josa` | nessun controllo: usa la GPU se c'è | rete 2D su sfera | basso (memoria), ma gira comunque su Metal |
| `mri_exvivo_strip`, `mri_exvivo_norm` (`exvivo/`) | senza `--gpu` usa `with tf.device('/cpu:0')` | — | probabilmente **non affetto** (placement esplicito su CPU), da verificare |

`mri_synthseg` e `mri_synthmorph` sono già descritti sopra.

### B. Tool PyTorch con `conv3d` su volumi grandi (CPU senza oneDNN)

| tool | rete / input | stima buffer vol2col per singola conv | rischio |
|---|---|---|---|
| `mri_WMHsynthseg` (`mri_WMHsynthseg/WMHSynthSeg/inference.py`) | `unet3d.UNet3D`, `f_maps=64`, volume a 1 mm; `--device cpu` di default. `--crop` limita a 192×224×192 | conv 64→64 a 192×224×192 (8,3 M voxel): **≈57 GB**; la prima conv del decoder (192 canali in ingresso, concat) ≈170 GB | **molto alto** |
| `recon-any` (`recon_any/recon-any/inference.py`, lanciato da `run_recon-any` con `--cpu`) | `UNet3D`, `f_maps=64`, volume intero | come sopra, decine/centinaia di GB | **molto alto** |
| `mri_super_synth` (`mri_super_synth/SuperSynth/frugal_models.py`) | conv "a mano" con `torch.nn.functional.conv3d`; nel decoder spezza già i canali a gruppi di 24 per risparmiare memoria (su GPU), ma il vol2col resta su tutto il volume | ≥27·24·N·4 B per conv a piena risoluzione (≈21 GB a 8,3 M voxel), di più per le conv dello skip | **alto** |
| `mris_estimate_wm` (topofit) | `ImageUnet` (Conv3d), crop 96×144×208 (2,9 M voxel), fino a 64 canali | ≈20 GB | **alto** su Mac da 8-16 GB |
| `mri_pglands_seg` | `UNet3D` interno, 24 feature, crop 96³ | ≈4-5 GB | medio-basso |
| `mri_histo_atlas_segment_fireants`, `mri_3d_photo_recon` | solo `conv3d` a 1 canale / depthwise (smoothing, kernel separabili), più una UNet **2D** in photo_recon | buffer ≈ lunghezza kernel × volume | basso (più lenti che pesanti) |
| `mri_easywarp` | torch solo per interpolazione, nessuna conv | — | non affetto |

### Pipeline che li usano (quindi affette su Apple Silicon)

- **`recon-all`** (v8): `mri_synthstrip` (riga ~1635, già fixato sul branch), `mri_synthseg ... --cpu` se non si usa la GPU (riga ~1654-1656, **OOM su Metal misurato**), `mri_synthsr` senza `--cpu` se `DoSynthSR` (riga ~1535), `fs-synthmorph-reg` → `mri_synthmorph` (righe ~2053; `$gpuopt` in `mri_synthmorph/fs-synthmorph-reg` righe 315 e 406).
- **`post-recon-all`**: synthstrip, `mri_synthseg --cpu`, `mri_sclimbic_seg`, `mri_segment_hypothalamic_subunits`.
- **`recon-all-clinical.sh`**: `mri_synthseg --parc --robust --cpu`, `mri_synthsr --cpu`, `mri_synth_surf.py --cpu` (righe ~276, 289, 302): tutti su Metal nonostante `--cpu`.
- **`rca-rcac-prep`**: `mri_synthseg`, `mri_synthsr --cpu`.
- `run_recon-any` (B), `mri_entowm_seg`, `mri_mcadura_seg`, `mri_vsinus_seg` (via `mri_sclimbic_seg`), `infant_recon_all`, `fs-eddy`, `epidewarp.fsl` (via `mri_synthstrip`, già fixato).

### Fix proposto, generalizzato

1. **Metal (A)**: invece di correggere tool per tool, aggiungere un helper unico (ad es. in `python/freesurfer`, oppure in surfa/neurite) del tipo `hide_gpus()` che chiama `tf.config.set_visible_devices([], 'GPU')`, e usarlo in tutti i punti in cui oggi si scrive `CUDA_VISIBLE_DEVICES='-1'` (elenco sopra, più synthseg/synthmorph). Per `mri_easyreg`/`mri_easyatlas` va chiamato sempre, visto che il tool è pensato solo per CPU. In alternativa (più drastica) togliere/disattivare `tensorflow-metal` nell'fspython darwin_arm64.
2. **PyTorch senza oneDNN (B)**: generalizzare `conv3d_slabs` di synthstrip in un modulo condiviso che gestisca kernel k×k×k con stride 1, padding qualunque e `groups`, e applicarlo come patch di `torch.nn.Conv3d.forward` / `F.conv3d` solo quando `x.device.type == 'cpu'` e oneDNN non è disponibile. Così `UNet3D` (WMHSynthSeg, recon-any, pglands), topofit e le conv "a mano" di SuperSynth vengono coperte senza toccare le reti. Le conv 1×1×1 (`conv1` di SuperSynth, testa finale) non hanno il problema.
3. **Priorità di verifica in CI** (estendere `matrix.json` con nuovi `tool`): `mri_synthsr --cpu` e `recon-all-clinical` (A, alto impatto, stesso schema di synthseg), poi `mri_WMHsynthseg` e `mris_estimate_wm` (B). Su Linux/Intel misurare il riferimento, su arm64 confermare OOM/kill prima e dopo il fix.

## Verifica per tool su FreeSurfer 8.2.0 (CI, dicembre 2026)

**Stato:** fix applicati sul branch (commit `f42dfebd43`, `12b48e2826`, poi `47e26b38eb` per `padding='same'`) e verificati tool per tool sul **pacchetto ufficiale 8.2.0**, su Linux e su macOS arm64. **Le misure sono complete.** Gli aggiornamenti post-release `fs820_updates.sh` sono applicati in tutte le run Linux e nelle run Mac finali (19 dicembre: pglands, josa, synth_surf, torch_b sul crop); la prima serie Mac (macOS 15/26) è senza aggiornamenti, che comunque non toccano gli script dei tool testati.

### Come è fatto il test

- `.github/synthmorph-mem/tooltest.sh <gruppo>`: installa 8.2.0 (Linux dal `.deb` ubuntu24, perché 8.2.0 non ha più il tar.gz; Mac dal `.pkg` darwin_arm64), applica `fs820_updates.sh` (rispondendo `y` al prompt per file), e costruisce un **albero ombra** con gli script originali patchati (`patches82/*.patch`, diff contro i file installati di 8.2.0) più `fspylegacy/cpu_conv3d.py`. Ogni caso gira **orig** (tool installato) e **patched**, con un watchdog che misura la memoria del process group (Linux: RSS + swap; macOS: colonna `mem` di `top`, ≈ footprint, che include la memoria GPU Metal) e uccide oltre soglia/tempo.
- Su Linux, per i tool PyTorch, anche **nomkldnn** (patched con `torch.backends.mkldnn.enabled=False`) e **orignomkldnn** (originale senza oneDNN): riproducono su x86 il percorso `slow_conv3d` del Mac.
- `tt_compare.py` confronta orig/patched (etichette: frazione voxel uguali e Dice; immagini: max/mean diff e correlazione; superfici: distanza vertici); il job `compare` confronta gli output Mac con l'**orig Linux** come riferimento (`cross-platform/cross.csv`).
- Runner: Linux ubuntu-24.04 (4 vCPU, 16 GB; i test girano in un cgroup con `memory.high=13G`, altrimenti a ~15 GB l'agente del runner perde la connessione), macOS 15 e 26 arm64 (M1 virtuale, 3 core, **7 GB**, GPU "Apple Paravirtual device").
- Risultati: `ci-results/synthmorph-mem/run-*/tt-*/` (`runs.csv`, `compare.csv`) e `run-50266222897-1/cross-platform/cross.csv`.

### A. TensorFlow + Metal: risultati

Footprint di picco su macOS arm64 (macOS 15 / 26), "orig" = tool installato (finisce su Metal anche con `--cpu`), "patched" = GPU nascosta con `tf.config.set_visible_devices([], 'GPU')`.

| caso | orig su Metal | patched (CPU) | output Mac vs Linux |
|---|---|---|---|
| `mri_synthseg --cpu` | 17,0 GB (10 min) / **timeout 45 min** | 11,8–12,0 GB, 11–20 min | orig: **segmentazione vuota** (Dice 0, solo lo sfondo coincide); patched: **identica** a Linux |
| `mri_synthseg --parc --robust --cpu` | 16,4 GB / **timeout** | 10,5 GB, 15–17 min | orig: **Dice 0**; patched: identica |
| `mri_synthsr --cpu` | 12,4 GB | 7,4 GB | orig: **corr 0,03** (immagine inutilizzabile); patched: corr 1, max diff 1/255 |
| `mri_synthsr` senza `--cpu` (come lo chiama `recon-all -synthsr`) | 12,4 GB | — | orig: **corr 0,03** |
| `mri_synthsr_hyperfine --cpu` | 12,5 GB | 7,6 GB | orig: corr 0,86; patched: corr 1 (diff 5e-4) |
| `mri_synth_surf.py --cpu` | **OOM su GPU** (`OOM ... [1,256,256,256,72] ... device:GPU:0`), 8,8 GB | 9,3 GB, 3,5 min | patched: segmentazioni identiche a Linux, immagini con diff ≤ 0,002 |
| `mri_synthmorph -m affine` | 9,0 GB | 4,6 GB | entrambi corr 1 con Linux (CPU Mac: max diff 18 su bordi, interpolazione) |
| `mri_synthmorph -m joint` | **OOM su GPU** (`ResourceExhaustedError ... device:GPU:0`, 17–18 GB) | 12,3 GB, 50 min (macOS 15; timeout 90 min su macOS 26) | patched: corr 1 con Linux |
| `mri_segment_hypothalamic_subunits --cpu` | **crash** (la predizione è vuota → `TypeError` nel postprocessing), 10,6 GB | 6,4 GB | patched: identica a Linux |
| `mri_sclimbic_seg` | 4,3 GB | 2,5 GB | entrambi identici a Linux |
| `mri_easyreg` | **timeout 45 min** / exit 1 a 21 GB | 17 GB, 31–38 min | orig: **Dice 0**; patched: segmentazioni identiche a Linux |
| `mri_segment_thalamic_nuclei_dti_cnn --cpu` | 13,0 GB | 12,9 GB | entrambi identici a Linux: **non affetto** in pratica |
| `mri_exvivo_strip` | 6,8 GB | 6,8 GB | identici: **non affetto** (placement esplicito su CPU), confermato |
| `mri_claustrum_seg` (nessuna opzione CPU) | OOM (Metal e CPU) sul runner da 7 GB | — | su Linux CPU OOM oltre 16 GB: limite del tool, non del fix; non misurabile sui runner |
| `mris_register_josa` | 1,1 GB | 1,1 GB | orig = GPU nascosta = Linux (≤ 0,08 µm): **non affetto**. Nel test `mris_remove_intersection` (richiede la licenza FS) è sostituito da una copia |

Su Linux orig e patched danno output **identici** per tutti i tool TF (il fix lì non cambia niente).

**Osservazione importante: su Metal non è solo un problema di memoria, gli output sono sbagliati.** synthseg (segmentazione vuota), synthsr, easyreg e hypothalamic su Metal producono risultati inutilizzabili o vanno in crash, in modo deterministico (stessi numeri su macOS 15 e 26). Caveat: i runner sono VM con GPU paravirtualizzata, quindi **va verificato su un Mac fisico** se anche lì Metal dà output errati; il consumo di memoria e l'OOM erano invece già stati osservati in locale. In ogni caso la conclusione per `recon-all` è netta:
- `recon-all` 8.2.0 chiama `mri_synthseg ... --cpu` quando non c'è `-gpu`: su Apple Silicon oggi finisce su Metal;
- `recon-all -synthsr` chiama `mri_synthsr` **senza** `--cpu` anche se `$UseGPU` è falso: su Mac usa sempre Metal (va aggiunto `if(! $UseGPU) set cmd = ($cmd --cpu)`, oltre al fix di TF).

### B. PyTorch senza oneDNN: risultati

| caso | Mac orig | Mac patched | Linux senza oneDNN orig → patched | output |
|---|---|---|---|---|
| `mri_synthstrip` | **ucciso a 30–32 GB** (11–14 min) | 4,4–4,8 GB, ~1 min | 15 GB e crash → 4,5 GB | maschere identiche a Linux |
| `mris_estimate_wm` (topofit) | 25,6 GB, 5–6 min | 4,7 GB, <1 min | 15 GB, 11–12 min → 4,1 GB | Mac orig = patched **bit a bit**; vs Linux oneDNN ≤ 0,8 µm |
| `dsurffe fit-cortex` (deepsurfer) | 25,6–25,9 GB, 6–7 min | 6,2 GB, 1 min | 15 GB → 5,2–6,6 GB | `.srf` bit-identici orig/patched; vs Linux ≤ 1,6 µm |
| `mri_pglands_seg --center_crop` | 2,97 GB | 2,88 GB | 3,2 GB → 2,7–3,2 GB (orig con oneDNN 0,6 GB) | identici: **non affetto** (crop 96³, buffer sotto soglia). Sul Mac 8.2.0 serve `FREESURFER_HOME_FSPYTHON` (`SetUpFreeSurfer.sh`) |
| Linux senza oneDNN, volume intero (run 50254572061) | — | — | WMH: orig ucciso → patched completa; SuperSynth: orig chiede **119,6 GB** (`DefaultCPUAllocator: can't allocate memory`) → patched completa; recon-any: orig ucciso → patched completa | patched vs oneDNN: WMH identico, SuperSynth Dice ≥ 0,99997, immagini ±1 livello di grigio |
| Linux, crop 128³ (run 50281279561) | — | — | orig = patched bit a bit per WMH, recon-any, SuperSynth; senza oneDNN SuperSynth supera la rete QC (fix `'same'`) | recon-any senza oneDNN: diff 1,4e-4 |
| `mri_WMHsynthseg` (volume intero) | **muore a 32 GB** in 2,5 min | completa in 40 min, ma ~31 GB (attivazioni della UNet a 64 feature, non vol2col) | — (16 GB di RAM non bastano) | vedi crop |
| `mri_WMHsynthseg`, crop 128³ | **ucciso a 31,7 GB** | 6,9 GB, 3 min | orig = patched (con oneDNN) | Mac patched = Linux: **identico** |
| `recon-any` (volume intero) | muore in 2,5 min | oltre 30 GB dopo 29 min | — | vedi crop |
| `recon-any`, crop 128³ | **ucciso a 30,7 GB** | ~5 GB, 2,5 min | orig = patched | Mac patched = Linux: segmentazioni identiche, immagini diff 3e-4 |
| `mri_super_synth` (volume intero) | **ucciso a 30 GB** in 3 min | il primo fix si fermava sulla rete QC (`padding='same'` non gestito → buffer da 50,6 GB); corretto in `47e26b38eb` | — | vedi crop |
| `mri_super_synth`, crop 128³ | **timeout 45 min** a 24,6 GB | 6,2 GB, 10 min | orig = patched | Mac patched = Linux: segmentazione identica, immagini ±1 livello di grigio, Dice ≥ 0,99995 |

Su Linux con oneDNN orig e patched sono identici (il wrapper non si installa). Senza oneDNN `patched` e `orignomkldnn` sono bit-identici: lo slab non cambia i numeri; le uniche differenze (≤ 1,3 µm sui vertici) sono tra il kernel oneDNN e `slow_conv3d`.

Note:
- `cpu_conv3d.conv3d_slabs` ora gestisce anche `padding='same'` (anche con padding asimmetrico per kernel pari, kernel anisotropi, dilation, groups): l'autotest `.github/synthmorph-mem/cpu_conv3d_test.py` confronta 18 configurazioni con la conv non spezzata e sono tutte bit-identiche.
- WMH-SynthSeg, recon-any e SuperSynth a 1 mm su volume intero restano pesanti anche col fix (attivazioni da 2–13 GB per tensore): il fix toglie il buffer vol2col (decine di GB) ma su un Mac da 8–16 GB serviranno comunque swap o crop.

### Problemi dei pacchetti 8.2.0 emersi durante il test

- Linux: 8.2.0 è distribuito solo come `.rpm`/`.deb`; `fs820_updates.sh` rifiuta sistemi che non riconosce (es. Ubuntu 26.04, oggi `ubuntu-latest` su GitHub) e chiede conferma file per file (`read -n 1`).
- macOS: `mri_pglands_seg` richiede `FREESURFER_HOME_FSPYTHON`, impostata solo da `SetUpFreeSurfer.sh` (il wrapper `fspython` del Mac non la imposta).
- `mri_claustrum_seg` è uno script `tcsh` (su Ubuntu va installato `tcsh`, come per `recon-all`).
- `mris_register_josa` senza `-m` cerca il modello in `.`: va passato `-m $FREESURFER_HOME/models/mris_register_josa_20241121_lh.h5`.
- Note sul banco di prova: su macOS `yes y | ...` non termina mai se SIGPIPE è ignorato (il `yes` BSD ignora l'errore di scrittura) e bloccava i job dopo `fs820_updates.sh`: ora le risposte sono finite. L'immagine `macos-14` non è più supportata; i job arm64 vengono spesso annullati con "not acquired" per mancanza di runner, conviene lanciarne uno o due per volta.

### Dove sta il fix PyTorch comune (per le prossime release)

- Il workaround è uno solo, `python/fspylegacy/cpu_conv3d.py` (`limit_cpu_conv3d_memory()` sostituisce `torch.nn.functional.conv3d` e `torch.conv3d` solo se oneDNN manca); ogni tool ha solo le stesse 6 righe di import e chiamata, con fallback se il modulo non c'è: in quel caso, solo se PyTorch non ha oneDNN (es. macOS arm64), il tool stampa su stderr `Warning: fspylegacy.cpu_conv3d not found: ... CPU 3D convolutions may need tens of GB of memory` e prosegue; con oneDNN (Linux, Mac Intel) resta silenzioso. Anche `mri_synthstrip` ora usa il modulo comune (prima aveva una sua `conv3d_slabs` limitata a 3×3×3): verificato su macOS 15 (orig ucciso a 31,7 GB, patched 4,7 GB in 94 s, maschera identica a Linux) e su Linux (orig = patched = patched senza oneDNN).
- `fspylegacy` è il posto giusto per le prossime release: in `dev` (dopo 8.2.0) è il pacchetto in cui FreeSurfer installa il codice Python dei suoi tool. `python/setup.py` lo elenca accanto a `fsbindings`, `packages_install()` in `python/CMakeLists.txt` lo installa con `pip install --target python/packages` (lo stesso meccanismo che in 8.2.0 installa `fsbindings`), e i wrapper in `bin` fanno `from fspylegacy.<tool> import main` (synthseg, synthstrip, sclimbic, pglands, claustrum sono symlink in `python/fspylegacy/`). Verificato in locale che `pip install python/ --target ...` include `fspylegacy/cpu_conv3d.py`. In 8.2.0 `fspylegacy` non esisteva ancora: per questo nei test su 8.2.0 il modulo è aggiunto a mano.
- Alternative scartate: `fsbindings` (installato anche in 8.2.0, ma è il pacchetto dei binding C++); `surfa`/`neurite` (pacchetti esterni in `site-packages`, servirebbe una loro release e surfa non dipende da torch); una copia per tool (codice duplicato).
