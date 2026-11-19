#!/usr/bin/env bash
set -euo pipefail

ROOT=$PWD
PY_DIR="$ROOT/py_utils"
DATA_DIR=$ROOT/output/binary

FIRSTLAST=true
GIF=false
GIF_FPS=5
PLOTS=()
EXPERIMENT="dry-air"
EXPERIMENT_SET=false

usage() {
    cat <<EOF
Usage:
    ./post.sh [options] <exp> <plot> [<plot> ...]

Experiment: 
    dry-air
    sprite
    exoplanet
    transport

Plots:
    particle
    field
    density_electron
    density_pos
    density_neg
    density_charge
    transport    Swarm transport data (mobility, diffusion, rates, Townsend
                 coefficients) from output/particle_data.txt -> figs/transport.
                 Averaging window: [postprocessing.transport] in the config.

Options:
    --all        Plot every available output file.
    --firstlast  Plot only the first and last files (default).
    --gif        Plot every file (forces --all) and assemble GIFs in figs/gifs.
    --fps N      GIF frame rate (default 5).
    -h, --help   Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            FIRSTLAST=false
            shift
            ;;
        --firstlast)
            FIRSTLAST=true
            shift
            ;;
        --gif)
            GIF=true
            shift
            ;;
        --fps)
            GIF_FPS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        # "transport" is both an experiment and a plot: the first
        # experiment name given selects the experiment, the rest are plots.
        dry-air|sprite|exoplanet|transport)
            if [[ "$EXPERIMENT_SET" == false ]]; then
                EXPERIMENT="$1"
                EXPERIMENT_SET=true
            elif [[ "$1" == transport ]]; then
                PLOTS+=("$1")
            else
                echo "Experiment given twice: $EXPERIMENT and $1"
                exit 1
            fi
            shift
            ;;
        particle|field|density_electron|density_pos|density_neg|density_charge)
            PLOTS+=("$1")
            shift
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done



# A GIF needs every frame
if [[ "$GIF" == true ]]; then
    FIRSTLAST=false
fi

if [[ ${#PLOTS[@]} -eq 0 ]]; then
    echo "Please specify at least one parameter to plot."
    usage
    exit 1
fi

OUTDIR="$ROOT/figs"
mkdir -p "$OUTDIR"
rm -rf $OUTDIR/*
mkdir $OUTDIR/histograms

CONFIG_DIR="$ROOT/configs"

CONFIG_FILE="$CONFIG_DIR/${EXPERIMENT}.toml"

module load cray-python/3.11

echo "I am plotting...."

python3 "$PY_DIR/postprocessing.py" \
    --config "$CONFIG_FILE" \
    --output "$OUTDIR" \
    --data_dir "$DATA_DIR" \
    --swarm_file "$ROOT/output/particle_data.txt" \
    $( [[ "$FIRSTLAST" == true ]] && echo "--firstlast" ) \
    $( [[ "$GIF" == true ]] && echo "--gif --gif_fps $GIF_FPS" ) \
    --plots "${PLOTS[@]}"

echo "I'm done plotting! Made figures in " $OUTDIR