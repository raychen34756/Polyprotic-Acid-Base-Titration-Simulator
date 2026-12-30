from data import get_pka,parse_pka,list_acids
from chemistry import solve_pH



def test_valid_inputs():
    result=parse_pka("2.15, 7.20, 12.35")
    assert result==[2.15, 7.2, 12.35],f'預期 [2.15, 7.2, 12.35]，實際得到 {result}'
    result=parse_pka("4.76")
    assert result==[4.76],f'預期 [4.76]，實際得到 {result}'
    result=parse_pka("2.15，7.20")
    assert result==[2.15, 7.2],f'預期 [2.15, 7.2]，實際得到 {result}'
    result=parse_pka("2.15 7.20")
    assert result==[2.15, 7.2],f'預期 [2.15, 7.2]，實際得到 {result}'

def raises_value_error(text):
    """回傳 parse_pka(text) 是否丟出 ValueError。"""
    try:
        parse_pka(text)
    except ValueError:
        return True
    return False

def test_invalid_inputs():
    assert raises_value_error("abc"),f'應報錯，非數字'
    assert raises_value_error("7.2, 2.15"),f'應報錯，未從小到大排列'
    assert not raises_value_error("4.76"),f'不應報錯'    # 正常輸入不該報錯
    assert raises_value_error(""),f'應報錯，至少需要一個數字'
    assert raises_value_error("2.15, 20"),f'應報錯，數字應介於 0 到 14 之間'
    assert raises_value_error("-1"),f'應報錯，數字應介於 0 到 14 之間'
    assert raises_value_error("nan"),f'應報錯，數字應介於 0 到 14 之間'
    assert raises_value_error("inf"),f'應報錯，數字應介於 0 到 14 之間'
    assert raises_value_error("2.15, 2.15"),f'應報錯，數字須嚴格遞增'
    assert raises_value_error("1,2,3,4,5,6"),f'應報錯，上限 5 個'
    assert raises_value_error("-0.1"),f'應報錯，數字應介於 0 到 14 之間'
    assert raises_value_error("14.1"),f'應報錯，數字應介於 0 到 14 之間'
    assert not raises_value_error("0"),f'不應報錯'
    assert not raises_value_error("14"),f'不應報錯'
    assert not raises_value_error("1,2,3,4,5"),f'不應報錯'

def test_matches_database():
    Ca = 0.1
    Va = 0.025
    Cb = 0.1
    for name in list_acids():
        pka_db = get_pka(name)
        text = ", ".join(str(p) for p in pka_db)

        # 第一層：list 完全相同
        assert parse_pka(text) == pka_db, f"{name}：應完全相同，實際得到 {parse_pka(text)}"

        # 第二層：端對端，在幾個代表性的 Vb 比較 pH
        for Vb in (0.0, 0.5 * Va, Va, 1.5 * Va):
            pH_custom, _, _ = solve_pH(parse_pka(text), Ca, Va, Cb, Vb)
            pH_db, _, _ = solve_pH(pka_db, Ca, Va, Cb, Vb)
            assert abs(pH_custom - pH_db) < 1e-9, f"{name} 在 Vb={Vb} 不一致"

if __name__ == "__main__":
    test_valid_inputs()
    test_invalid_inputs()
    test_matches_database()
    print("\n第五階段所有檢查通過 ✔")







