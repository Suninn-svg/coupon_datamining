"""Cấu hình chung cho toàn bộ pipeline Đồ án Khai thác Dữ liệu."""

from pathlib import Path

# Đường dẫn thư mục gốc và dữ liệu đầu vào
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "in-vehicle-coupon-recommendation.xlsx"
RAW_SHEET_NAME = "in"

PREPROCESSED_DATA_PATH = PROJECT_ROOT / "Du_Lieu_Sau_Khi_PreProcess.xlsx"
PREPROCESSED_TRAIN_SHEET = "Train"
PREPROCESSED_TEST_SHEET = "Test"

# Thư mục đầu ra
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PROCESSED_DIR = OUTPUT_DIR / "processed"
CLEAN_COUPON_PATH = PROCESSED_DIR / "clean_coupon.csv"
MODELS_DIR = OUTPUT_DIR / "models"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
EDA_FIG_DIR = FIGURES_DIR / "eda"
DM_FIG_DIR = FIGURES_DIR / "datamining"
MODEL_FIG_DIR = FIGURES_DIR / "models"
WAREHOUSE_DIR = PROJECT_ROOT / "warehouse"
WAREHOUSE_SQL_DIR = WAREHOUSE_DIR / "sql"

# Cờ tùy chọn cho GĐ3: mặc định False (chỉ chạy thực nghiệm đặc trưng từ luật khi bật True)
USE_RULE_FEATURES = False

# Hạt giống ngẫu nhiên đảm bảo tái lập kết quả
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COL = "Y"

# Các cột loại bỏ do khuyết thiếu quá nhiều, hằng số hoặc đa cộng tuyến
DROP_COLS_RAW = ["car", "toCoupon_GEQ5min", "direction_opp"]

# 5 cột tần suất hành vi tiêu dùng
FREQ_COLS = [
    "Bar",
    "CoffeeHouse",
    "CarryAway",
    "RestaurantLessThan20",
    "Restaurant20To50",
]

# Ánh xạ loại coupon -> cột tần suất tương ứng (dùng cho Feature Engineering)
COUPON_TO_FREQ_COL = {
    "Bar": "Bar",
    "Coffee House": "CoffeeHouse",
    "Carry out & Take away": "CarryAway",
    "Restaurant(<20)": "RestaurantLessThan20",
    "Restaurant(20-50)": "Restaurant20To50",
}

# Thứ tự mã hóa Ordinal cho các biến có bản chất thứ bậc
FREQ_ORDER = ["never", "less1", "1~3", "4~8", "gt8"]

AGE_ORDER = ["below21", "21", "26", "31", "36", "41", "46", "50plus"]

INCOME_ORDER = [
    "Less than $12500",
    "$12500 - $24999",
    "$25000 - $37499",
    "$37500 - $49999",
    "$50000 - $62499",
    "$62500 - $74999",
    "$75000 - $87499",
    "$87500 - $99999",
    "$100000 or More",
]

EDUCATION_ORDER = [
    "Some High School",
    "High School Graduate",
    "Some college - no degree",
    "Associates degree",
    "Bachelors degree",
    "Graduate degree (Masters or Doctorate)",
]

EXPIRATION_ORDER = ["2h", "1d"]

TIME_ORDER = ["7AM", "10AM", "2PM", "6PM", "10PM"]

ORDINAL_MAPPINGS = {
    "Bar": {v: i for i, v in enumerate(FREQ_ORDER)},
    "CoffeeHouse": {v: i for i, v in enumerate(FREQ_ORDER)},
    "CarryAway": {v: i for i, v in enumerate(FREQ_ORDER)},
    "RestaurantLessThan20": {v: i for i, v in enumerate(FREQ_ORDER)},
    "Restaurant20To50": {v: i for i, v in enumerate(FREQ_ORDER)},
    "age": {v: i for i, v in enumerate(AGE_ORDER)},
    "income": {v: i for i, v in enumerate(INCOME_ORDER)},
    "education": {v: i for i, v in enumerate(EDUCATION_ORDER)},
    "expiration": {v: i for i, v in enumerate(EXPIRATION_ORDER)},
    "time": {v: i for i, v in enumerate(TIME_ORDER)},
}

# Các biến định danh (Nominal) cho One-Hot Encoding ở kịch bản 2 & 3
NOMINAL_COLS = [
    "destination",
    "passenger",
    "weather",
    "coupon",
    "gender",
    "maritalStatus",
    "occupation",
]


def ensure_output_dirs() -> None:
    """Tạo toàn bộ cấu trúc thư mục đầu ra nếu chưa tồn tại."""
    for d in [
        OUTPUT_DIR,
        PROCESSED_DIR,
        MODELS_DIR,
        TABLES_DIR,
        FIGURES_DIR,
        EDA_FIG_DIR,
        DM_FIG_DIR,
        MODEL_FIG_DIR,
        WAREHOUSE_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
