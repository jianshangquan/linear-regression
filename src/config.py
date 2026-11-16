"""ပရောဂျက်တစ်ခုလုံး သုံးသော မူရင်းတန်ဖိုးများ (JS `config.js` နှင့် ဆင်တူ)။"""

from pathlib import Path

# __file__ = ဤဖိုင်၏ လမ်းကြောင်း
# parents[1] = src/ မှ တစ်ဆင့်အပေါ်တက် → project root
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"  # regression.csv + true_params.csv ထားသော ဖိုလ်ဒါ
OUTPUT_DIR = ROOT / "output"  # ပုံများ + result.json ထားသော ဖိုလ်ဒါ

# --- Synthetic regression ဒေတာ မူရင်းများ (dataset.py သုံး) ---
N_SAMPLES = 200  # နမူနာအရေအတွက် (အတန်း)
N_FEATURES = 1  # feature အရေအတွက် — [x0] (1D → မျဉ်းဆွဲရလွယ်)
TRUE_WEIGHTS = [2.5]  # စစ်မှန် မျဉ်း — y = 2.5 * x + bias + noise
TRUE_BIAS = -1.0  # စစ်မှန် intercept (bias)
NOISE_STD = 1.5  # y ပေါ်တွင် Normal noise အရွယ် (ကြီးလေ → ပိုပျံ့)
FEATURE_LOW = -5.0  # feature ထုတ်သည့် အနိမ့်ဆုံး
FEATURE_HIGH = 5.0  # feature ထုတ်သည့် အမြင့်ဆုံး
SEED = 42  # ကျပန်းထုတ်ခြင်း ထပ်တူရအောင်

# --- Gradient descent မူရင်းများ (linear_regression.py / main.py သုံး) ---
LEARNING_RATE = 0.05  # ခြေလှမ်းအရွယ် — ကြီးလေ → မြန် / မတည်ငြိမ်နိုင်
N_EPOCHS = 200  # epoch အများဆုံး (မပြီးသေးလျှင်ပင် ရပ်)
TOLERANCE = 1e-6  # |Δloss| ဤအောက်ရောက်ရင် early stop
