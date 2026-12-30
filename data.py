"""data.py - 常見酸的 pKa 資料庫(25 °C,數值為文獻近似值)。

pKa 以 list 儲存，依序為 pKa1, pKa2, ...。
"""

ACIDS = {
    "磷酸":   {"formula": "H3PO4",    "pKa": [2.15, 7.20, 12.35]},
    "檸檬酸": {"formula": "C6H8O7",   "pKa": [3.13, 4.76, 6.40]},
    "碳酸":   {"formula": "H2CO3",    "pKa": [6.35, 10.33]},
    "草酸":   {"formula": "H2C2O4",   "pKa": [1.25, 4.27]},
    "硫化氫": {"formula": "H2S",      "pKa": [7.00, 13.00]},
    "甘胺酸": {"formula": "H2Gly+",   "pKa": [2.34, 9.60]},
    "醋酸":   {"formula": "CH3COOH",  "pKa": [4.76]},
}


def list_acids():
    """回傳資料庫中所有酸的名稱(list)。"""
    return list(ACIDS.keys())


def get_pka(name):
    """依名稱取得 pKa list;找不到時丟出 KeyError 並提示可用名稱。"""
    if name not in ACIDS:
        raise KeyError(f"資料庫沒有「{name}」，可用的酸：{', '.join(list_acids())}")
    return list(ACIDS[name]["pKa"])


def get_formula(name):
    """取得化學式字串。"""
    return ACIDS[name]["formula"]

def parse_pka(text):
    """把使用者輸入的字串轉成 pKa list。

    例： "2.15, 7.20, 12.35" → [2.15, 7.2, 12.35]
    輸入不合理時丟出 ValueError，並附上說明訊息。
    """
    parts=text.replace("，"," ").replace(","," ").replace("、"," ").split()
    numbers=[]
    for p in parts:
        try:
            numbers.append(float(p))
        except ValueError:
            raise ValueError(f'「{p}」不是數字') from None
    if len(numbers)==0:
        raise ValueError("請至少輸入一個數字") 
    if len(numbers)>5:
        raise ValueError("請輸入 5 個以內的pKa值")
    for n in numbers:
        if not (0<=n<=14):
            raise ValueError(f'pKa= {n} 超出範圍，必須在 0 到 14 之間') 
    for i in range(len(numbers)-1):
        if numbers[i]>=numbers[i+1]:
            raise ValueError(f'{numbers[i]} 大於等於 {numbers[i+1]}，請由小到大輸入 pKa') 
    return numbers

    




