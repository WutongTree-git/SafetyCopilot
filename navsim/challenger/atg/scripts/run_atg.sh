SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATG_ROOT="${CHALLENGER_ATG_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
INPUT_DIR="${CHALLENGER_INPUT_DIR:-${ATG_ROOT}/data}"

# python3 run_es.py --batch_in "${INPUT_DIR}/batch_0010.pkl" \
#                 --batch_out outputs/results/batch_0010_adv.pkl \
#                 --ckpt ckpts/checkpoints/ig360_adv.ckpt \
#                 --obj 1 \
#                 --temperature 1.0 \
#                 --cem_iters 5 \
#                 --seed 0


#=============================子图引导脚本============================================================
python3 "${ATG_ROOT}/run_es_tmp.py" \
    --batch_in "${INPUT_DIR}/batch_0878.pkl" \
    --batch_out "${ATG_ROOT}/outputs/results/batch_0002_adv_left_front.pkl" \
    --ckpt "${ATG_ROOT}/ckpts/checkpoints/ig360_adv.ckpt" \
    --target_description "右前方，切入" \
    --temperature 1 \
    --cem_iters 5 \
    --seed 0 \
    --vis_out_dir "${ATG_ROOT}/outputs/bev_visualizations"
