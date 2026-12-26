# agy-vision

Engine determinística de QA visual e de áudio em **Rust Edition 2024 puro** (zero dependências `cc`/bindings C/C++ como OpenCV ou FFmpeg) acompanhada de um header single-file C11/C++20 ([`include/rqa_dump.h`](include/rqa_dump.h)), ledger anti-atalho em `redb` e servidor MCP `stdio` (JSON-RPC 2.0).

---

## 1. Visão Geral e Arquitetura

O workspace é compilado para o toolchain `x86_64-pc-windows-gnullvm` (configurado em [`.cargo/config.toml`](.cargo/config.toml) com `x86_64-w64-mingw32-clang.exe` e `llvm-ar.exe`) sem nenhuma crate `cc` ou biblioteca nativa externa — inclusive o hashing BLAKE3-256 usa implementação pura em [`crates/av-format/src/blake3_pure.rs`](crates/av-format/src/blake3_pure.rs).

| Crate | Responsabilidade | Principais módulos / dependências |
| :--- | :--- | :--- |
| `av-format` | Contrato `.rqabuf` + leitura transparente de `.png`, mmap zero-copy (`MmapRqaBuffer`), conversões sRGB/linear, parser `DumpManifest` (incluindo bloco opcional `l10n`), BLAKE3 puro | `bytemuck`, `half`, `image` (PNG), `memmap2`, `serde`, `serde_json` |
| `av-video` | Auditoria paralela por tiles `64x64`, 7 regras determinísticas de renderização, diff golden e pranchas PNG 2×2 | `rayon`, `image` (PNG only), `av-format` |
| `av-audio` | Leitura/escrita IEEE Float32 pré-clamp (com fallback PCM) e 4 regras DSP determinísticas | `hound`, `realfft`, `av-format` |
| `av-l10n` | QA determinístico de localização/tradução de jogos: 7 regras `L10N_*`, PaddleOCR v4 ONNX dinâmico (`load-dynamic`, zero `cc`) + Stage 0 pure-Rust + ponte `gametrans` | `ort` (`load-dynamic`), `libloading`, `rayon`, `image`, `av-format`, `av-video`, `av-audio` |
| `av-cli` | Binário `agy-vision`, subcomandos CLI (`verify-visual`, `capture-html`, etc.), cache BLAKE3, captura HTML paralela com telemetria DOM, FSM anti-atalho em `qa_ledger.redb`, gerador HTML e servidor MCP `stdio` (13 tools) | `clap`, `redb`, `postcard`, `av-format`, `av-video`, `av-audio`, `av-l10n` |

---

## 2. Contrato Binário `include/rqa_dump.h` e `--qa-dump`

[`include/rqa_dump.h`](include/rqa_dump.h) é um header C11/C++20 standalone. Defina `RQA_DUMP_IMPLEMENTATION` em exatamente uma unidade de tradução para compilar os helpers inline.

### Layout de 64 bytes (`RqaBufHeader`)

Todos os campos são **little-endian**. O cabeçalho ocupa exatamente **64 bytes**, alinhando o início do payload no offset `64` para `mmap` e leituras SIMD/AVX2.

| Offset | Tamanho | Campo | Tipo C | Descrição |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `magic[8]` | `uint8_t[8]` | Assinatura fixa `"RQABUF01"` |
| `8..12` | 4 | `width` | `uint32_t` | Largura em pixels (`> 0`) |
| `12..16` | 4 | `height` | `uint32_t` | Altura em pixels (`> 0`) |
| `16..20` | 4 | `row_pitch_bytes` | `uint32_t` | Stride por linha em bytes (`>= width * bpp`; `0` auto-calcula em `rqa_init_header`) |
| `20..22` | 2 | `pixel_format` | `uint16_t` | Enum `RqaPixelFormat` (`1..6`) |
| `22..24` | 2 | `semantic` | `uint16_t` | Enum `RqaSemantic` (`1..8`) |
| `24..28` | 4 | `frame_index` | `uint32_t` | Índice do frame capturado |
| `28..32` | 4 | `scale_factor` | `float` | Fator de escala de resolução (ex.: `1.0f`, `4.0f`) |
| `32..36` | 4 | `depth_near` | `float` | Plano near (opcional) |
| `36..40` | 4 | `depth_far` | `float` | Plano far (opcional) |
| `40..44` | 4 | `flags` | `uint32_t` | Bitmask `RQA_FLAG_*` |
| `44..48` | 4 | `reserved_pad` | `uint32_t` | Padding explícito (obrigatório `0`) |
| `48..56` | 8 | `payload_bytes` | `uint64_t` | Deve ser exatamente `row_pitch_bytes * height` |
| `56..64` | 8 | `reserved_hash` | `uint64_t` | Reservado (`0`) |

### Formatos de Pixel (`RqaPixelFormat`)

| Valor | Constante C | Enum Rust (`av-format`) | Bytes/pixel | Float |
| :--- | :--- | :--- | :--- | :--- |
| `1` | `RQA_FMT_RGBA8_UNORM` | `Rgba8Unorm` | 4 | Não |
| `2` | `RQA_FMT_BGRA8_UNORM` | `Bgra8Unorm` | 4 | Não |
| `3` | `RQA_FMT_RGBA16F` | `Rgba16f` | 8 | Sim |
| `4` | `RQA_FMT_R32F` | `R32f` | 4 | Sim |
| `5` | `RQA_FMT_R16F` | `R16f` | 2 | Sim |
| `6` | `RQA_FMT_R8_UNORM` | `R8Unorm` | 1 | Não |

### Semânticas (`RqaSemantic`)

| Valor | Constante C | Nomes aceitos no `manifest.json` | Papel |
| :--- | :--- | :--- | :--- |
| `1` | `RQA_SEM_SCENE_RAW` | `scene_raw`, `sceneraw` | Cor da cena antes de pós-processamento |
| `2` | `RQA_SEM_DEPTH` | `depth`, `depth_buffer` | Depth buffer |
| `3` | `RQA_SEM_FOG_TRANS` | `fog_trans`, `fogtrans`, `fog_transmittance` | Transmitância do fog (`0.0..1.0`) |
| `4` | `RQA_SEM_AO_RAW` | `ao_raw`, `aoraw`, `ssao_raw` | Oclusão ambiente bruta (`0.0..1.0`) |
| `5` | `RQA_SEM_SCENE_POSTFX` | `scene_postfx`, `scenepostfx`, `postfx` | Cena após AO/fog/bloom/tonemap |
| `6` | `RQA_SEM_UI_PLANE` | `ui_plane`, `uiplane`, `ui` | Plano isolado de interface (UI) |
| `7` | `RQA_SEM_FINAL` | `final`, `final_composite` | Frame final composto (usado em golden diff e flicker) |
| `8` | `RQA_SEM_NATIVE_1X` | `native_1x`, `native1x` | Referência nativa 1× (usada em `VIS_TONEMAP_CRUSH`) |

### Flags (`RqaBufHeader.flags`)

| Bit | Constante C | Constante Rust | Significado |
| :--- | :--- | :--- | :--- |
| `1 << 0` | `RQA_FLAG_REVERSED_Z` | `FLAG_REVERSED_Z` | Depth buffer usa Reversed-Z |
| `1 << 1` | `RQA_FLAG_PREMULTIPLIED_ALPHA` | `FLAG_PREMULTIPLIED_ALPHA` | Canal alpha pré-multiplicado (usado na composição de `ui_plane`) |
| `1 << 2` | `RQA_FLAG_TOP_LEFT_ORIGIN` | `FLAG_TOP_LEFT_ORIGIN` | Origem no canto superior esquerdo (quando ausente, lê invertido verticalmente) |
| `1 << 3` | `RQA_FLAG_SRGB` | `FLAG_SRGB` | Payload codificado em espaço sRGB |

### Flags CLI do instrumento (`rqa_parse_cli_options`)

`rqa_parse_cli_options` preenche `RqaCliOptions` (`qa_frames` inicia em `2`):
- `--state <path>`: caminho do savestate/cena a carregar.
- `--qa-dump <dir>`: diretório de saída do dump (define `enabled = true`).
- `--qa-warmup <n>`: frames de aquecimento antes da captura.
- `--qa-frames <n>`: quantidade de frames a capturar (padrão `2`).
- `--qa-audio-ms <ms>`: duração da janela de áudio em milissegundos.
- `--qa-headless`: executa sem janela visível.

### Exemplo curto em C/C++

```c
#define RQA_DUMP_IMPLEMENTATION
#include "rqa_dump.h"

int main(int argc, char **argv) {
    RqaCliOptions opt;
    if (rqa_parse_cli_options(argc, argv, &opt) != RQA_OK || !opt.enabled) {
        return 1;
    }

    RqaBufHeader hdr;
    if (rqa_init_header(
            &hdr,
            1280, 720, 0,
            RQA_FMT_RGBA8_UNORM,
            RQA_SEM_FINAL,
            0,
            1.0f, 0.1f, 1000.0f,
            RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB) != RQA_OK) {
        return 1;
    }

    /* payload_rgba8: ponteiro com 1280 * 720 * 4 bytes */
    rqa_write_buf_file("dump/f0_final.rqabuf", &hdr, payload_rgba8, (size_t)hdr.payload_bytes);

    /* audio_f32_stereo: amostras IEEE float32 intercaladas L/R pré-clamp */
    rqa_write_wav_f32_stereo("dump/audio.wav", 48000, audio_f32_stereo, frame_count);
    return 0;
}
```

---

## 3. Formato `manifest.json`

O manifesto descreve uma captura de cena (`schema_version: 1`). Caminhos relativos são resolvidos em relação ao diretório do próprio `manifest.json`. `frames[].buffers` aceita tanto um objeto `{ "<semantic>": "<path>" }` quanto uma lista `[{ "semantic": "...", "path": "..." }]`.

Quando `binary_path` existe no disco, o `agy-vision` calcula o BLAKE3 real do executável (ignorando `binary_blake3` declarado para evitar spoofing); `binary_blake3` só é usado como fallback quando o binário não está presente no disco.

```json
{
  "schema_version": 1,
  "project_id": "my-recomp-game",
  "binary_path": "../../build/game_recomp.exe",
  "binary_blake3": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "scene_id": "town_fountain_fog",
  "scene_static": true,
  "backend": "vulkan",
  "frame_graph_order": [
    "gbuffer",
    "ao",
    "fog",
    "tonemap",
    "ui_composite",
    "present"
  ],
  "telemetry": {
    "validation_errors": 0,
    "nan_vertex_rejections": 0,
    "audio_ring_underruns": 0
  },
  "frames": [
    {
      "frame_index": 0,
      "buffers": {
        "scene_raw": "f0_scene_raw.rqabuf",
        "fog_trans": "f0_fog_trans.rqabuf",
        "ao_raw": "f0_ao_raw.rqabuf",
        "scene_postfx": "f0_postfx.rqabuf",
        "ui_plane": "f0_ui.rqabuf",
        "final": "f0_final.rqabuf",
        "native_1x": "f0_native_1x.rqabuf"
      }
    },
    {
      "frame_index": 1,
      "buffers": [
        { "semantic": "final", "path": "f1_final.rqabuf" }
      ]
    }
  ],
  "audio": {
    "wav_path": "audio_capture.wav",
    "reference_wav_path": "audio_reference_1x.wav"
  },
  "l10n": {
    "target_lang": "pt-BR",
    "source_lang": "ja",
    "prepared_json_path": ".gametrans/insertion/prepared_pt-BR.json",
    "font_widths_path": ".gametrans/insertion/font_widths.json",
    "reference_untranslated_path": "ref_jp.png",
    "source_glyph_sheets": ["jp_font_sheet.png"],
    "fmv_manifest_path": ".gametrans/fmv/manifest.json",
    "audio_time_ms": 1500,
    "allow_eastern_chars": ["○", "×"],
    "enable_paddle_ocr": true,
    "expected_boxes": [
      {
        "box_id": "dlg_0",
        "scene_id": "sc_001",
        "line_id": "l1",
        "page_index": 0,
        "expected_text": "Olá, guerreiro!",
        "source_text": "こんにちは",
        "roi": [16, 140, 288, 64],
        "border_inset_px": 2,
        "role": "dialogue"
      }
    ]
  }
}
```

> **Suporte transparente a `.png`:** `MmapRqaBuffer::open` detecta automaticamente a assinatura PNG (`\x89PNG\r\n\x1a\n`) e decodifica como `Rgba8Unorm` (`FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB`), permitindo auditar capturas `.png` diretamente além de `.rqabuf`.

---

## 4. Regras Determinísticas de Auditoria

### Vídeo (`av-video`)

Cada buffer é processado em tiles `64x64` em paralelo via `rayon` e agregado em ordem determinística de índice de tile. Sempre que uma regra baseada em pixels falha (ou no `diff-golden`), uma prancha PNG 2×2 (`diag_<RULE_ID>.png` ou `diag_GOLDEN_DIFF_<scene>.png`) é gerada com os quadrantes:
- **Q1 (Superior Esquerdo):** Imagem base / referência esperada.
- **Q2 (Superior Direito):** Frame atual auditado.
- **Q3 (Inferior Esquerdo):** Heatmap térmico amplificado sobre a máscara de erro + retículo verde em `worst_bbox_px`.
- **Q4 (Inferior Direito):** Zoom estrito 4× Nearest-Neighbor centralizado em `worst_bbox_px`.

| Regra (`rule_id`) | Condição / Buffers exigidos | Critério determinístico |
| :--- | :--- | :--- |
| `VIS_VULKAN_VALIDATION` | Sempre avaliada | Falha se `telemetry.validation_errors > 0`. |
| `VIS_NAN_GEOMETRY` | Sempre avaliada (telemetria + buffers float `RGBA16F`/`R32F`/`R16F`) | Falha se `telemetry.nan_vertex_rejections > 0` ou se qualquer pixel de buffer float contiver `NaN`/`Inf`. |
| `VIS_SOLID_OR_BLANK_FRAME` | `final` (`w >= 16`, `h >= 16`) | Falha se `>= 99.8%` dos pixels finitos estiverem dentro de span de luminância `<= 0.012` e `active_tiles == 0` (captura telas pretas/brancas/sólidas travadas sem falsos positivos em starfields/UI com contraste `>= 0.2%`). |
| `VIS_UI_POSTFX_BLEED` | `frame_graph_order` e/ou `ui_plane` + `scene_postfx` + `final` | Falha se houver pass de pós-FX (`bloom`, `ao`, `ssao`, `hbao`, `fog`, `tonemap`, `dof`, `postfx`, etc.) após `ui*` no frame graph, ou se pixels opacos da UI (`alpha >= 0.95`) divergirem da composição esperada por mais de `3/255`. |
| `VIS_AO_OVER_FOG` | `fog_trans` + (`ao_raw` ou `scene_raw` + `scene_postfx`) | Sob fog denso (`fog_trans <= 0.20`), falha se a atenuação de AO ou o escurecimento residual exceder `fog_trans + 0.05`. |
| `VIS_TEMPORAL_FLICKER` | `scene_static: true` e `frames.len() >= 2` com `final` | Compara `final` dos frames `0` e `1`; falha se qualquer pixel divergir acima de `3/255`. |
| `VIS_TONEMAP_CRUSH` | `final` + `native_1x` | Compara histogramas de luminância Rec.709 (256 bins) nos extremos (`0..=2` e `253..=255`); falha se o excesso delta ultrapassar `0.15`. |

### Áudio (`av-audio`)

Lê arquivos WAV em **IEEE Float32 pré-clamp** (com fallback para PCM inteiro) via `hound` e análise espectral com `realfft`.

| Regra (`rule_id`) | Condição | Critério determinístico |
| :--- | :--- | :--- |
| `AUD_TRUE_PEAK_CLIP` | `audio.wav_path` presente | Filtro FIR polifásico de 4 fases × 12 taps/fase (janela Blackman, DC unitário) para oversampling 4×; falha se houver amostra não-finita ou pico real `> 1.0` (`0.0 dBFS`). |
| `AUD_CLICK_POP` | `audio.wav_path` presente | Calcula 2ª derivada `|x[i] - 2x[i-1] + x[i-2]|` e compara contra `15.0x` a mediana local de até 32 vizinhos (16 à esquerda + 16 à direita fora de `[i-2..=i+2]`), com piso absoluto `0.15`. |
| `AUD_UNDERRUN_GAP` | `audio.wav_path` ou `telemetry.audio_ring_underruns > 0` | Falha se `telemetry.audio_ring_underruns > 0` ou se houver trechos internos de zeros digitais (`|s| <= 1e-6` por `>= max(sample_rate/1000, 32)` amostras) cercados por áudio ativo (`RMS >= 0.01` em janelas de 10 ms antes e depois). |
| `AUD_PITCH_DRIFT` | `audio.wav_path` + `audio.reference_wav_path` | FFT Hann de 16384 pontos via `realfft` mapeada em perfil logarítmico `1 cent/bin` (`50 Hz..8000 Hz`) + correlação cruzada com interpolação parabólica sub-cent; falha se correlação `>= 0.25` e `|drift| > 15.0 cents` (identifica desvios clássicos `44.1 kHz <-> 48 kHz` de ~`146.7 cents`). |

### Localização / Tradução (`av-l10n`)

Carrega `.rqabuf` ou `.png` transparentemente, integra artefatos do `gametrans` (`prepared_<lang>.json`, `font_widths.json`, `fmv/manifest.json`/`.srt`) e utiliza PaddleOCR v4 ONNX dinâmico (`libloading` + `ort` `load-dynamic` carregando `onnxruntime.dll` em tempo de execução, sem `cc`, com pré-filtro Stage 0 pure-Rust e fallback CLI `AGY_VISION_OCR_CMD`/`GAMETRANS_STAGE1_OCR_CMD`).

| Regra (`rule_id`) | Condição / Entradas | Critério determinístico |
| :--- | :--- | :--- |
| `L10N_UNTRANSLATED_SOURCE` | `reference_untranslated_path`, PaddleOCR dinâmico, `source_glyph_sheets` ou idioma alvo ocidental | Falha se a ROI tiver IoU `>= 0.90` contra o frame original não traduzido, se o OCR detectar caracteres orientais fora de `allow_eastern_chars` / texto igual a `source_text`, se houver match NCC `>= 0.88` contra `source_glyph_sheets` ou blocos quadrados densos com topologia de traços CJK. |
| `L10N_EXPECTED_TEXT_MISMATCH` | `expected_text` / `prepared_<lang>.json` (`char_count >= 5`) | Falha se a quantidade de bandas de linha divergir grosseiramente do esperado, se a largura renderizada for `< 45%` da esperada por `font_widths.json` (truncamento precoce), ou se OCR latino de alta confiança (`>= 0.80`) tiver similaridade `< 0.35`. |
| `L10N_BOX_OVERFLOW_CLIP` | `roi` + `border_inset_px` / `box_w_px` / `box_h_px` | Distingue molduras estáticas contínuas (`> 70%` do perímetro uniforme) e falha se glifos invadirem `border_inset_px` ou os limites da caixa (`>= 4` pixels). |
| `L10N_MOJIBAKE_GARBLED_GLYPH` | Bandas de texto na ROI (+ OCR opcional) | Falha ao detectar blocos *tofu* sólidos (`w >= 5, h >= 7`, fill `>= 0.88`), xadrez/tile corrompido (`XOR rate > 0.62`), buracos anômalos (`> 2.6 * space_px`) no meio de palavras PT-BR com diacríticos, ou tags vazadas (`{COLOR`, `<VAR`, `[RAW:`, `%s`, `%d`, `\n`). |
| `L10N_LINE_OVERLAP_EMPTY` | `expected_text` visível | Falha se a caixa estiver vazia (`< 12` pixels de glifo / `< 0.2%`) ou se 2+ linhas esperadas colidirem numa única mancha vertical contínua `>= 1.75 * cell_h` sem vale intermediário. |
| `L10N_TEXTURE_ALPHA_HALO` | `ui_plane` ou `platform_alpha_mode` (`ps2_tm2`, `ps1_tim`) | Detecta escala alpha PS2 TM2 `0..128` não expandida (`max_alpha` em `[0.45, 0.53]`, nenhum pixel `> 0.60`) e halos retangulares opacos PS1 TIM / chroma-key (`>= 60%` preto/magenta/verde opaco ao redor dos glifos). |
| `L10N_SUBTITLE_UNDUB_SYNC` | `fmv_manifest_path` (`.srt` ou `manifest.json`) + `audio_time_ms` ou `role: "subtitle"` + WAV | Falha se faltar legenda durante cue ativo (`±120 ms`) ou fala ativa (`RMS >= 0.025`), ou se houver legenda presa durante cue `skip: true` / silêncio `> 300 ms`. |

---

## 5. FSM Anti-Atalho em `qa_ledger.redb`

O ledger persistente (`qa_ledger.redb`, via `redb` + `postcard`) mantém as tabelas `scene_records` (chave `(project_id, binary_blake3, scene_id)`), `project_meta` (`project_id`) e `golden_records` (`(project_id, scene_id)`).

```
  register_required_scenes ──► Pending
                                  │
             run-scene / run-batch ▼
                         ┌───────┴───────┐
                         ▼               ▼
                      Passed          Failed ◄──┐
                         │               │      │ waive-scene (somente Failed;
                         │               └──────┴─► Waived { reason, waived_by }
                         │                          proibido em Stale/Pending/Passed)
                         ▼
         [binary_blake3 muda no disco]
                         │
                         ▼
                       Stale  (invalidação automática; exige re-execução)
```

Regras de integridade aplicadas automaticamente:
- **Revalidação de binário no disco:** `suite-status`, `waive-scene` e `build-gallery` recalculam o BLAKE3 de `binary_path` no disco. Se o executável mudou desde a última execução, todos os registros anteriores passam para `Stale` e as cenas obrigatórias sob o novo hash são marcadas como `Stale`.
- **Proibição de waiver em `Stale`/`Pending`:** `waive-scene` só é aceito para cenas em `Failed` (ou atualização de `Waived`) após revalidar o binário no disco; retorna erro `WaiverForbidden` em `Stale`, `Pending` ou `Passed`.
- **Bloqueio de `build-gallery` / `av_build_gallery`:** `verify_gallery_gate` recusa gerar `gallery.html` se o projeto não tiver cenas registradas ou se qualquer cena obrigatória estiver `Pending`, `Stale` ou `Failed` sem waiver.

---

## 6. Uso via CLI e Configuração MCP `stdio`

### Build e Testes

```powershell
cargo build --release
cargo test --workspace
```

### Subcomandos da CLI (`agy-vision`)

Códigos de saída: `0` = aprovado (`passed`/`ready`), `2` = reprovado ou bloqueado pela auditoria, `1` = erro de I/O, formato, argumento ou gate.

```powershell
# Verificação visual fechada (PNG / RQABUF / HTML / manifest.json / diretório) com cache BLAKE3 e loop FSM
agy-vision verify-visual --target captures/ --profile auto --loop-id ui_pass --project my-app --out-dir out/diag

# Auditoria stateless de um único manifesto (gera JSON + diag_*.png)
agy-vision check-dump --manifest captures/scene_a/manifest.json --out-dir out/diag --profile full

# Audita uma cena (opcionalmente executando antes o alvo com --exec) e grava em qa_ledger.redb
agy-vision run-scene --ledger qa_ledger.redb --manifest captures/scene_a/manifest.json --exec .\game.exe --qa-dump captures/scene_a

# Audita um lote de manifestos (pré-registra todas as cenas como Pending antes de rodar)
agy-vision run-batch --ledger qa_ledger.redb --manifest captures/a/manifest.json --manifest captures/b/manifest.json

# Consulta estado da suíte revalidando o BLAKE3 do binário no disco
agy-vision suite-status --ledger qa_ledger.redb --project my-recomp-game --binary-path .\build\game.exe

# Promove e compara buffer Final contra golden reference
agy-vision promote-golden --ledger qa_ledger.redb --manifest captures/scene_a/manifest.json
agy-vision diff-golden --ledger qa_ledger.redb --manifest captures/scene_a/manifest.json --out-dir out/diag

# Concede waiver explícito para cena Failed (bloqueado em Stale/Pending)
agy-vision waive-scene --ledger qa_ledger.redb --project my-recomp-game --scene scene_a --reason "Known pre-existing fog artifact" --waived-by reviewer

# Valida o gate da FSM e gera gallery.html
agy-vision build-gallery --ledger qa_ledger.redb --project my-recomp-game --output out/gallery.html --binary-path .\build\game.exe

# Auditoria direta de localização em um PNG ou manifest.json
agy-vision check-l10n --image dlg.png --expected-text "Olá, coração!" --roi 8,12,140,36 --out-dir out/diag

# Gera plano de amostragem anti-atalho a partir do gametrans e pré-registra Pending no ledger
agy-vision plan-l10n --ledger qa_ledger.redb --project bof4_ptbr --gametrans-dir C:\projetos\bof4 --target-lang pt-BR --binary-path .\bof4.iso --out-dir out/l10n_plan

# Verifica disponibilidade dinâmica de onnxruntime.dll + modelos PaddleOCR v4 ONNX
agy-vision ocr-status

# Prepara/valida modelos PaddleOCR v4 ONNX + onnxruntime.dll no diretório canônico (offline ou --download)
agy-vision setup-ocr --from-dir C:\models\ppocr_v4
agy-vision setup-ocr --download

# Captura HTML local sem roubar foco (dark/light/both) e roda VIS_SOLID_OR_BLANK_FRAME + av-l10n opcional
agy-vision capture-html --html-path .\out\gallery.html --color-scheme both --out-dir out\captures
```

### Servidor MCP `stdio` (`agy-vision mcp`)

O servidor implementa JSON-RPC 2.0 sobre `stdin`/`stdout` (protocolo `2024-11-05`) detectando automaticamente framing **NDJSON** (uma linha JSON por mensagem) ou **`Content-Length`** (cabeçalho HTTP-style, limite de `16 MiB` por mensagem).

Perfis suportados via `--profile`:
- `full` (padrão): expõe todas as **13 tools** e executa vídeo + áudio (+ `av-l10n` quando `l10n` estiver presente no manifesto).
- `visual`: expõe **9 tools** (7 tools de vídeo/suíte + `av_verify_visual` + `av_capture_html`) e executa regras visuais/UI/textura.
- `audio`: executa apenas regras de áudio e oculta/desabilita `av_verify_visual`, golden diff, `capture-html` e tools `l10n`.
- `l10n`: expõe **11 tools** (`av_verify_visual`, `av_suite_status`, `av_run_scene`, `av_run_batch`, `av_check_dump`, `av_check_l10n`, `av_plan_l10n`, `av_ocr_status`, `av_setup_ocr`, `av_capture_html`, `av_build_gallery`) e executa apenas regras de localização.

#### Snippet para Antigravity / Claude Code

```json
{
  "mcpServers": {
    "agy-vision": {
      "command": "agy-vision",
      "args": [
        "mcp",
        "--profile",
        "full",
        "--ledger",
        "qa_ledger.redb"
      ]
    }
  }
}
```

#### Tools MCP expostas

| Tool | Obrigatórios | Opcionais | Descrição |
| :--- | :--- | :--- | :--- |
| `av_verify_visual` | `targets` | `before_targets`, `profile`, `loop_id`, `project_id`, `max_iterations`, `out_dir`, `max_tokens_mode`, `ledger_path`, `color_scheme`, `width`, `height`, `query`, `browser_bin`, `target_lang`, `expected_text`, `verbose` | Entry point universal closed-loop: autodetecta `.png`/`.rqabuf`/`.html`/`manifest.json`/diretório, usa cache BLAKE3 em `qa_ledger.redb` (`<5ms` em hits), roda regras `TEX_*`/`UI_*`/`UI_DOM_*`/`VIS_*`, rastreia iterações (`PASS`/`FIX_AND_RETRY`/`STAGNATED_ESCALATE`), gera no máximo 1 `diag_summary.png` em falhas e emite JSON ultra-compacto + `visual_inspector_model: "flash"` + `fix_model` calibrado. |
| `av_suite_status` | `project_id` | `ledger_path`, `binary_path`, `verbose` | Revalida o BLAKE3 do binário no disco e retorna o estado FSM das cenas em `qa_ledger.redb`. |
| `av_run_scene` | `manifest_path` | `ledger_path`, `diag_out_dir`, `profile`, `exec_command`, `verbose` | Executa comando opcional, audita o manifesto, grava o resultado no ledger e retorna o relatório. |
| `av_run_batch` | `manifests` | `ledger_path`, `diag_out_dir`, `profile`, `verbose` | Pré-registra e audita uma lista de manifestos no ledger. |
| `av_check_dump` | `manifest_path` | `diag_out_dir`, `profile`, `verbose` | Auditoria stateless de um manifesto (vídeo, áudio, `l10n`, PNGs 2×2 e `recommended_model` alinhado ao `model-router`). |
| `av_diff_golden` | `manifest_path` | `ledger_path`, `project_id`, `scene_id`, `diag_out_dir`, `verbose` | Compara o buffer `final` atual contra o golden promovido (gera `diag_GOLDEN_DIFF_<scene>.png` em divergências). |
| `av_promote_golden` | `manifest_path` | `ledger_path`, `project_id`, `scene_id` | Promove o buffer `final` validado como referência golden em `qa_ledger.redb`. |
| `av_build_gallery` | `project_id`, `output_html` | `ledger_path`, `binary_path` | Revalida BLAKE3 no disco, aplica o gate anti-atalho da FSM e gera `gallery.html`. |
| `av_check_l10n` | — (`manifest_path`, `image_path` ou `image_paths`) | `image_paths`, `expected_text`, `source_text`, `roi`, `prepared_json_path`, `font_widths_path`, `reference_untranslated_path`, `source_glyph_sheets`, `fmv_manifest_path`, `audio_time_ms`, `allow_eastern_chars`, `enable_paddle_ocr`, `diag_out_dir`, `verbose`, etc. | Executa as 7 regras `L10N_*` + PaddleOCR dinâmico opcional sobre manifesto, `.png`/`.rqabuf` direto ou lote `image_paths`, gera pranchas 2×2 `diag_L10N_*.png` e emite `recommended_model` (`gemini-helium-medium` quando limpo, `gemini-helium-high` / `gemini-4-hydrogen-high` em falhas `L10N_*`). |
| `av_plan_l10n` | `project_id` | `prepared_json_path`, `gametrans_dir`, `target_lang`, `binary_path`, `binary_blake3`, `ledger_path`, `out_dir`, `max_samples`, `register_in_ledger` | Seleciona checkpoints críticos anti-atalho (100% diacríticos PT-BR, expansões, UI fixa, gráficos e FMV), grava scaffolds `manifest.json` e registra `Pending` em `qa_ledger.redb`. |
| `av_ocr_status` | — | `ocr_models_dir` | Verifica disponibilidade dinâmica de `onnxruntime.dll`, modelos PaddleOCR v4 ONNX, fallback CLI e `recommended_qa_model` (`gemini-helium-medium` / `flash`). |
| `av_setup_ocr` | — | `ocr_models_dir`, `from_dir`, `download`, `force`, `det_url`, `rec_url`, `dict_url`, `japan_rec_url`, `japan_dict_url`, `ort_url`, `verbose` | Prepara e valida o diretório canônico PaddleOCR v4 ONNX (`det.onnx`, `rec.onnx`, `ppocr_keys_v1.txt`, `japan_rec.onnx`, `japan_dict.txt`, `onnxruntime.dll`) via cópia local `--from-dir` ou download com `curl` (incluindo `onnxruntime.dll` oficial e modelo japonês dual). |
| `av_capture_html` | `html_path` | `out_dir`, `width`, `height`, `color_scheme`, `query`, `variants`, `virtual_time_ms`, `timeout_ms`, `browser_bin`, `check_l10n`, `target_lang`, `source_lang`, `expected_text`, `roi`, `verbose` | Renderiza `.html` local em modo headless isolado (sem roubo de foco) em variantes `dark`/`light`/customizadas e audita cada PNG (`VIS_SOLID_OR_BLANK_FRAME` + `av-l10n` opcional). |

### Integração com `agy-toolkit/model-router`

- Execuções determinísticas de QA (`av_*`, `insert_qa_vision`) rodam com teto `gemini-helium-medium` (`subagentModel: "flash"`).
- Os relatórios `DumpAuditReport`, `BatchAuditReport` e `av_check_l10n` incluem `recommended_model` indicando ao agente/orquestrador qual modelo usar caso precise corrigir uma reprovação:
  - **Tudo aprovado (`T0_QA_CLEAN`)**: `gemini-helium-medium` (`flash`).
  - **Falha de texto/overflow de localização (`L10N_GENERAL`)**: `gemini-helium-high` (`Gemini Helium (High)`, ou `gemini-4-neon-high` em cenas-chave/poemas).
  - **Falha de atlas/alfa TIM-TM2/sincronia FMV (`T1_ENGINEERING`)**: `gemini-4-hydrogen-high` (`Gemini Hydrogen (High)`).
  - **Falha de renderização/GPU/Vulkan/SPU2 (`T3_CRITICAL_SYSTEMS` — `VIS_*` / `AUD_*`)**: `gemini-4-neon-xhigh` (`Gemini Neon (XHigh)`).
