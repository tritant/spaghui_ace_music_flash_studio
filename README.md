# ACE Music Flash Studio for SpaghUI

Compose a song, turn an instrumental into a vocal arrangement, or edit and master an existing recording. This native [SpaghUI](https://github.com/orion4d/SpaghUI) node uses [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) and runs locally. The interface is in French.

![Composer with a 90 BPM blues example in 6/8](docs/composer.png)

## Installation

### SpaghUI Registry (recommended)

1. In SpaghUI, open **Custom Nodes Manager → Registry**.
2. Search for **ACE Music Flash Studio** by **tritant**.
3. Click **Install**, confirm the installation, then click **Restart SpaghUI**.

If the pack isn't listed yet, use the manual installation below.

### Manual installation with Git

From your SpaghUI root folder, run this command in PowerShell.

```powershell
git clone https://github.com/tritant/spaghui_ace_music_flash_studio.git data/custom_nodes/spaghui_ace_music_flash_studio
```

Restart SpaghUI and enable the pack in **Custom Nodes Manager** if needed.

### Open the Studio

Add **Audio → Ace music flash studio** to a new workflow.

The Studio automatically downloads the models and tools it needs.

**Checkpoint Flash** defaults to **Auto** and prefers INT8 ConvRot (6.92 GB). You can also select BF16 (10.65 GB). These are download sizes. CUDA generation requires a GPU with BF16 support for either checkpoint.

The default model folder is `models/ace_music/`. Put compatible Flash LoRAs in `models/loras/` or your configured LoRA folder.

## Make your first track

1. Open **Composer**. Describe the style, instruments and voice. Enter your own lyrics under **Paroles structurées**, using tags such as `[Verse 1]` and `[Chorus]`, or select **Instrumental**.
2. Set the duration, tempo and key. Leave the YAML plan blank to let Flash write it. For meters such as **6/8** and **6/4**, choose **Partition → Automatique**. The default **Sans partition** passes only the number of beats.
3. Click **Composer**. Select a take in **Historique** to listen, edit or start another version. Files are stored under `data/outputs/Ace_music_flash_studio/`.

Already have a recording? Use **+ Audio** and open **Cover**. Source **A** supplies the musical material. An optional reference **B** guides the sound. Both Composer and Cover offer **Influence B · Studio** and **Style · ACE Music 0.4.3**.

## Studio tools

| Tab | What you can do |
| --- | --- |
| **Cover** | Work from audio or an ABC score. Compare Studio with Reprise ACE and adjust score fidelity in Studio mode. |
| **Partition** | Edit ABC, view the piano roll and export multitrack MIDI. Compare SheetSage2 with Refined, Refined + HeadBeats, or Refined + HeadBeats + HeadMelody. |
| **Édition** | Rewrite a section, extend the song, insert a passage, cut on the beat or create a variation. For cuts and insertions, check the adaptive beat grid and adjust the first downbeat, tempo or meter by hand. |
| **Pistes** | Separate stems, adjust the mix and save a new version. |
| **Voix** | Transcribe lyrics, convert a voice or synthesize singing. |
| **Export** | Save WAV, FLAC, MP3, AAC or Opus. Export an MP4 visualizer in browsers that support WebCodecs. |

## Real-time mastering

Select a track and open **Édition → Mastering**. Loop a passage, switch the whole chain on or off, and adjust the interactive graphs while listening. Start with one of nine genre presets and save your own version without losing the original preset.

The chain includes denoising, parametric and dynamic EQ, resonance reduction, multiband and glue compression, a harmonic exciter, stereo imaging, normalization and a true-peak maximizer.

**Exporter le master · WAV** downloads a 32-bit float WAV and adds the same file to **Historique** as a new take marked **Masterisé**. Your source stays intact. The **Master** volume beside the stereo meter affects monitoring only.

![Mastering with the Blues preset, parametric EQ and Glue Compressor](docs/mastering.png)

## Connect to a workflow

Supply audio through **Source**, artwork through **Pochette**, or connect **Style**, **Paroles**, **Partition ABC** and **Seed**. The node exposes **Fichier** (file path), **Audio**, **ABC** and **Plan** outputs.

## License

**[Apache License 2.0](LICENSE)** is the default license for ACE Music Flash Studio.

Audio model weights have their own terms. Audio-to-ABC transcription uses [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) and [MERT](https://huggingface.co/m-a-p/MERT-v2-FullSong), which are for non-commercial use.
