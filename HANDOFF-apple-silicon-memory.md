# Handoff: consumo di RAM di synthmorph/synthseg su Apple Silicon

Branch: `claude/focused-mendel-kbw0mt` (repo `mauriliogenovese/freesurfer`).
Stato: **causa individuata e confermata con misure. Il fix non è ancora stato fatto**: è il compito della prossima sessione.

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
