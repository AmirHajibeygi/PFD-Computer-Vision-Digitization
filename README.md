# Rule-Based Digitization of Process Flow Diagrams

**PROCESS INTELLIGENCE · COMPUTER VISION**  
[Research portfolio](https://github.com/AmirHajibeygi) · [All projects](https://github.com/AmirHajibeygi?tab=repositories)

---

<div align="center">

<img src="figures/figure_09.png" alt="Example process-diagram recognition and connectivity output." width="680">

<sub>Example process-diagram recognition and connectivity output.</sub>

</div>

## Project at a glance

| | |
| --- | --- |
| **Problem** | How can equipment, streams and control connections be extracted from process flow diagrams? |
| **Method** | Combine image processing, equipment-specific recognition, OCR and line tracing. |
| **Result and scope** | The project reports 382 of 393 evaluated equipment elements detected; this reported evaluation has not been independently reproduced. |

**Contents:** [What the project does](#what-the-project-does) · [Example outputs](#example-outputs) · [Reported evaluation](#reported-evaluation) · [Repository contents](#repository-contents) · [Setup](#setup) · [Entry points](#entry-points) · [Limitations and verification](#limitations-and-verification) · [Project team](#project-team)

**Related projects:** [distillation process and control](https://github.com/AmirHajibeygi/Control-Process-Simulation)

---

> **Python setup:** Install the project dependencies with `python -m pip install -r requirements.txt`. Versions are unpinned; see the setup and limitations below for external software and configuration.

A computer-vision project for converting process flow diagram (PFD) images into structured information about equipment, process streams, instruments, and candidate control connections. The system combines OpenCV image processing, equipment-specific geometry, sample-symbol matching, and optical character recognition (OCR).

![Three-layer PFD digitization workflow](figures/figure_01.png)

*The workflow is organized into preparation, recognition, and connectivity layers.*

## What the project does

1. **Prepare the image:** identify the process region, process tables, and separate diagram strokes from the background.
2. **Recognize elements:** detect equipment families and instrument symbols using geometry and sample-based matching; use OCR for equipment tags and instrument labels where available.
3. **Reconstruct connectivity:** remove detected elements from line analysis, reconstruct process streams, trace controller signal paths, and identify candidate equipment and control connections.
4. **Review the outputs:** produce annotated views and structured information for inspection. Connections and labels are candidate interpretations and should be checked against the source diagram.

The equipment-detection approach uses explicit geometric rules and template matching rather than a detector trained on a labeled PFD collection. Some OCR components use pretrained recognition models, so the complete workflow is not purely rule-based.

## Example outputs

### Equipment recognition

![Pump and compressor recognition examples](figures/figure_03.png)

The equipment-specific detectors combine candidate generation with shape checks and, where available, tag evidence. Other examples cover heat exchangers, fired heaters, vessels, tanks, filters, and valves.

### Controller recognition and signal tracing

![Controllers and traced signal paths](figures/figure_08.png)

The controller stage detects and reads instrument symbols and traces signal paths. Related elements are assigned to control groups, helping the user identify candidate relationships among controllers, measured variables, equipment, and valves.

### Combined network

![Combined detection and connectivity results](figures/figure_09.png)

The combined view presents detected equipment, process streams, and control groups on the original diagram. Colors and labels distinguish detected elements and groups; they should be verified before engineering use.

A [guide to all ten project figures](figures/README.md) includes additional recognition and performance examples.

## Reported evaluation

In the project evaluation, 382 of 393 equipment elements across the evaluated categories were reported as correctly detected, corresponding to **97.2% recall** for those elements. Performance depends on the diagrams, class definitions, symbol appearance, and quality of the input. The supplied materials also report controller-connection performance; the evaluation data and calculations have not been independently reproduced in this repository preparation.

## Repository contents

| File or folder | Purpose |
| --- | --- |
| `Connection_detection_1.py` | Coordinates table processing, equipment detection, stream reconstruction, equipment families, and controller connections. |
| `CorPFD_1.py` | Process-region cropping utility. |
| `H&M_Table_1.py` | Table detection and extraction. |
| `Remove_PFD_detected_elements.py` | Coordinates equipment detectors and creates equipment-removal outputs. |
| `Streamline_Detection.py` | Process-line extraction and reconstruction. |
| `PFD_Equipment_Families.py` | Relates detected equipment to reconstructed stream families. |
| `ControllerDetection.py` | Instrument/controller recognition and signal-path processing. |
| `Pump_Detection_1.py`, `PFD_Valve_1.py` | Pump and valve detectors. |
| `Exchanger_Detection_1.py`, `Furnace_1.py` | Heat-exchanger and fired-heater detectors. |
| `Column_Drum_Tower_Reactor_Detection_1.py`, `StorageTankeDetection_1.py`, `Filter_Detection_1.py` | Vessel/column, tank, and filter detectors. |
| `detect_compressors_blowers_1.py`, `Turbin_expanders_1.py` | Rotating-equipment detectors. |
| `Pump Samples/`, `Heat Exchangers Detection Samples/` | Supplied symbol-template images. |
| `figures/` | Project workflow, detection, control-connection, and evaluation illustrations. |

## Setup

The scripts use Python and, depending on the selected detector, OpenCV, NumPy, SciPy, scikit-image, XlsxWriter, pytesseract, EasyOCR, and PyTorch. The controller script also imports the local `PFD_Valve_1.py` module. OCR-based functionality may require a separately installed Tesseract executable or EasyOCR model files. A graphical desktop with Tkinter is needed when using file-selection dialogs.

The original scripts have not been packaged into a pinned environment; install the dependencies appropriate to your selected workflow and verify their compatibility. Some scripts contain Windows-specific default input paths and may require adjustment for your machine. Use your own PFD image and any additional symbol samples required by your diagram; the included pump and heat-exchanger images are templates, not full PFD test sheets.

## Entry points

The orchestrator exposes options for the input image, output folder, and symbol-sample folders. An example of its command syntax is:

```bash
python Connection_detection_1.py --image "path/to/pfd.png" --output "path/to/output" --pump-samples "Pump Samples" --exchanger-samples "Heat Exchangers Detection Samples"
```

This is an illustrative command, not a verified end-to-end run. Additional dependencies, OCR configuration, sample assets, and detector-specific settings may be needed. Inspect available arguments with:

```bash
python Connection_detection_1.py --help
```

For image cropping, the supplied utility accepts:

```bash
python CorPFD_1.py --image "path/to/pfd.png"
```

## Limitations and verification

- Symbol and connection detection depends on line quality, drawing conventions, scaling, tag visibility, and configuration. Overlapping lines, missing labels, and ambiguous contacts can produce errors.
- OCR output and inferred process/control connections require engineering review against the original diagram.
- Python files were checked for syntax during repository preparation. The complete pipeline, dependencies, figures, and numerical performance have not been independently reproduced in this environment.

## Project team

Amir Hajibeygi and Ramin Bozorgmehry Boozarjomehry — Department of Chemical and Petroleum Engineering, Sharif University of Technology.
