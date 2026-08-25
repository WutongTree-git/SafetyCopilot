# === 配置区域 ===
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATG_ROOT="${CHALLENGER_ATG_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# 1. 输入数据所在的目录
INPUT_DIR="${CHALLENGER_INPUT_DIR:-${ATG_ROOT}/data}"

# 2. 输出结果要保存的目录
OUTPUT_DIR="${ATG_ROOT}/outputs/results"

# 3. 可视化结果要保存的目录
VIS_OUTPUT_DIR="${ATG_ROOT}/outputs/bev_visualizations"

# 4. 你的Python脚本和模型检查点路径
PYTHON_SCRIPT="${ATG_ROOT}/run_es_new.py"
CKPT_PATH="${ATG_ROOT}/ckpts/checkpoints/ig360_adv.ckpt"

# 5. 你想测试的目标描述和通用参数
TARGET_DESC="右前方，切入"
TEMPERATURE=1
CEM_ITERS=5
SEED=0

# === 确保输出目录存在 ===
mkdir -p $OUTPUT_DIR
mkdir -p $VIS_OUTPUT_DIR

# === 主循环区域 ===
# 从 0 循环到 149
for i in {851..999}
do
    # 使用 printf 将数字格式化为4位数，不足的前面补0 (例如: 5 -> 0005, 27 -> 0027)
    # %04d 的意思是：4位数，用0填充
    BATCH_NUM=$(printf "%04d" $i)

    # 构造完整的文件路径
    INPUT_BATCH_PATH="${INPUT_DIR}/batch_${BATCH_NUM}.pkl"
    
    # 构造输出文件名 (这里我们先用一个占位符，因为最终文件名会在python脚本内部根据obj_id和行为生成)
    # 我们只需要传递输出目录给python脚本
    OUTPUT_BATCH_PATH="${OUTPUT_DIR}/" # 注意末尾的斜杠，表示这是一个目录

    # 检查输入文件是否存在，如果不存在则跳过
    if [ ! -f "$INPUT_BATCH_PATH" ]; then
        echo "Skipping, file not found: $INPUT_BATCH_PATH"
        continue
    fi

    # 打印当前正在处理的场景信息
    echo "=================================================================="
    echo "Processing Scene: batch_${BATCH_NUM}.pkl"
    echo "=================================================================="

    # 执行Python脚本
    python3 $PYTHON_SCRIPT \
        --batch_in "$INPUT_BATCH_PATH" \
        --batch_out "$OUTPUT_BATCH_PATH" \
        --ckpt "$CKPT_PATH" \
        --target_description "$TARGET_DESC" \
        --temperature $TEMPERATURE \
        --cem_iters $CEM_ITERS \
        --seed $SEED \
        --vis_out_dir "$VIS_OUTPUT_DIR"

done

echo "All scenes processed!"
