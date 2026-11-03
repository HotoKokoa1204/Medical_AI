# 血液透析 3 年全死因預後前處理流程全景報告 (Clean-Slate Preprocessing Pipeline Report)

**執行日期**: 2026-11-03  
**分支**: `feature/preprocess` (`c507072`)  
**依循標準與架構決策**: [ADR-0001 (預防資料外洩)](file:///e:/github/MedicalAI/AGILAB_MedicalAI/docs/adr/0001-baseline-preprocessing-and-leakage-prevention.md)、[ADR-0002 (極簡前處理與分層分組分割)](file:///e:/github/MedicalAI/AGILAB_MedicalAI/docs/adr/0002-clean-slate-minimalist-preprocessing-and-stratified-partition.md)、[GLOSSARY.md](file:///e:/github/MedicalAI/AGILAB_MedicalAI/GLOSSARY.md)  
**資料來源**: `AGILAB_MedicalAI/data/Kidit_Master_Baseline_V2.xlsx`  

---

## 1. 執行摘要 (Executive Summary)

本報告記錄並確認**血液透析 3 年全死因死亡風險預測**的全新前處理流程（Clean-Slate Minimalist Architecture）之完整落地與驗收結果。

針對過往版本中過度工程化（1,139 行程式碼、無依據刪除 292 筆訓練資料、特徵膨脹至 184 維、模式填補引發常模失真等）之技術債，本架構依循**方案一（徹底還原重構）**，落實以下核心規範：
1. **嚴格還原無損資料集**：完全廢止無醫學指引背書的 PCA $T^2/\text{SPE}$ 與確定性刪除，完整保留 $4,029$ 筆訓練集紀錄（零刪除），測試集 $1,112$ 筆完全保持未加工（Uncurated）狀態以貼近真實臨床場景。
2. **四級測量尺度分類系統（Four-Category Measurement Scales）**：將原始 104 個臨床輸入特徵嚴格劃分為**名目 (Nominal)**、**順序 (Ordinal)**、**離散 (Discrete)** 與**連續 (Continuous)** 四大類。
3. **分流填補與離散約束防護**：
   - 名目變數採用 `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`，自動捕捉缺失並編碼。
   - 數值型變數（順序、離散、連續）全數採用動態距離權重 `KNNImputer(n_neighbors=5, weights="distance")`，有效還原病人多維生化輪廓。
   - **嚴格離散性守恆約束（Discrete Constraint）**：自研 `DiscreteConstraintTransformer`，確保順序量表（如教育程度、活動與功能評估）與離散配方/次數（如共病計數、透析次數、透析鈣離子濃度 `CIC`）在 KNN 填補後**絕不殘留浮點小數**，強制吸附至法定階層與臨床合法配方階梯。
4. **管線與測試覆蓋**：程式碼重構後縮減至 532 行，Scikit-Learn 5-Fold Stratified Group CV 稽核就緒，單元測試 100% 通過（`5 passed in 3.79s`），Ruff 代碼檢查無瑕疵。

---

## 2. 端到端處理架構與流程圖 (End-to-End Workflow)

```mermaid
flowchart TD
    subgraph S1["階段一：原始數據與隊列構建 (Cohort Ingestion)"]
        A["原始 Excel 縱向母表<br/>Kidit_Master_Baseline_V2.xlsx<br/>(共 24,000+ 筆追蹤紀錄)"] --> B["滾動 3 年窗口標籤構建<br/>is_death_3yr 驗證<br/>(死亡: 0-1095天 / 存活: 追蹤>=3年)"]
        B --> C["有效透析隊列<br/>N = 5,141 筆, 1,385 位獨立病患<br/>整體死亡率: 18.85% (969/5,141)"]
    end

    subgraph S2["階段二：防外洩分組切分 (Anti-Leakage Partition)"]
        C --> D["病患層級切分 GroupShuffleSplit (80/20)<br/>分組依據: PatientID (無交叉重疊)"]
        D -->|80%| E1["訓練集原始隊列<br/>N = 4,029 (1,108 病患)<br/>死亡率: 19.16%"]
        D -->|20%| E2["獨立測試集原始隊列<br/>N = 1,112 (277 病患)<br/>死亡率: 17.72%"]
    end

    subgraph S3["階段三：臨床特徵工程與隔離 (Feature Engineering & Quarantine)"]
        E1 --> F1["特徵衍生與生理清洗<br/>- dialysis_vintage_years<br/>- ultrafiltration & uf_ratio (脫水解耦)<br/>- HD_ST 生理異常值重置為 NaN<br/>- is_extreme_hypokalemia (K < 2.5)"]
        E2 --> F2["測試集同步衍生<br/>(完全沿用訓練集規則)"]
        F1 --> G1["後見之明變數隔離 (Quarantine)<br/>剔除追蹤天數、死亡日期、死因等外洩因子"]
        F2 --> G2["測試集隔離外洩變數"]
    end

    subgraph S4["階段四：四類尺度管線轉換 (4-Category Pipeline)"]
        G1 --> H["輸入候選特徵: 104 個變數"]
        H --> I1["名目類 Nominal (53 變數)<br/>性別/婚姻/血型/透析通路/33種共病"]
        H --> I2["順序類 Ordinal (3 變數)<br/>education / genAssess / actAssess"]
        H --> I3["離散類 Discrete (5 變數)<br/>Comorb_Count / HD_WS / ID_U / MD_U / CIC"]
        H --> I4["連續類 Continuous (43 變數)<br/>生化常規/溶質動力學/透析機參數/年齡"]

        I1 --> J1["字串正規化 + One-Hot 編碼<br/>OneHotEncoder(drop='if_binary')<br/>展開為 92 個密集特徵"]
        I2 & I3 & I4 --> J2["多變量距離加權填補<br/>KNNImputer(k=5, weights='distance')"]
        J2 --> K["離散階梯約束器<br/>DiscreteConstraintTransformer<br/>- 順序量表整數化 & 邊界截斷<br/>- CIC 嚴格吸附至 [2.5, 3.0, 3.5]"]
        K --> L["連續標準化 (StandardScaler)"]
    end

    subgraph S5["階段五：資料集持久化與驗證 (Output Artifacts)"]
        J1 & L --> M1["訓練集 Cleaned Parquet<br/>train_cleaned_rolling_3yr.parquet<br/>維度: 4,029 x 145 (143 特徵 + 標籤 + 折別)"]
        G2 --> M2["測試集 Uncurated Parquet<br/>test_uncurated_rolling_3yr.parquet<br/>維度: 1,112 x 144 (143 特徵 + 標籤)"]
        E1 --> M3["5 折分層分組交叉驗證檔<br/>train_cv_folds.csv<br/>StratifiedGroupKFold (折間無病患重疊)"]
    end
```

---

## 3. 四大測量尺度分類與處理規範 (Four-Category Classification)

依據統計學測量層級與臨床透析醫學意義，本管線將 104 個臨床特徵分流為四大類別：

| 測量尺度 | 原始特徵數 | 包含欄位範例 | 缺失值處理策略 | 編碼 / 轉換管道 | 輸出維度 | 嚴格數值防護規則 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **名目 (Nominal)** | 53 | `sex`, `blood_type`, `marriage`, `Dialysis_type`, `AC`, `isEPO`, `AVF`, `AVG`, `PC_Cath`, `ST_Cath`, `Hx_HD`, `Hx_PD`, `CKD`, `ParaTx`, `VitD`, `Antihypert`, `IronSupp`, `HBsAg`, `Anti_HCV`, `is_extreme_hypokalemia`, 以及 33 種並存共病（`CHF`, `MI`, `DM`, `CAD`, `Stroke`...） | 保留缺失為獨立類別 `"nan"`，不強行填補 | `FunctionTransformer(astype(str))` + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` | 92 | 二元變數自動 drop 一欄以避免多重共線性；多元變數保留各 category 獨立欄位。 |
| **順序 (Ordinal)** | 3 | `education` (教育程度: 1-5)<br/>`genAssess` (整體功能狀態: 1-9)<br/>`actAssess` (日常活動量表: 20-100) | `KNNImputer(k=5, weights="distance")` | `DiscreteConstraintTransformer` 吸附整數階層 + `StandardScaler` | 3 | **嚴禁小數殘留**：<br/>• `education`: 四捨五入並截斷在 $[1, 5]$<br/>• `genAssess`: 四捨五入並截斷在 $[1, 9]$<br/>• `actAssess`: 依階梯除以 10 四捨五入後截斷在 $[20, 100]$ |
| **離散 (Discrete)** | 5 | `Comorb_Count` (共病總數: 0-33)<br/>`HD_WS` (每週透析天數: 1-4)<br/>`CIC` (透析液鈣離子濃度: 2.5, 3.0, 3.5)<br/>`ID_U` (注射藥劑計數: $\ge 0$)<br/>`MD_U` (常規藥物計數: $\ge 0$) | `KNNImputer(k=5, weights="distance")` | `DiscreteConstraintTransformer` 配方吸附 + `StandardScaler` | 5 | **嚴禁小數殘留**：<br/>• 次數與計數四捨五入並 clamp 下限 $\ge 0$<br/>• `CIC` 強制最近鄰映射至 $\{2.5, 3.0, 3.5\}$ |
| **連續 (Continuous)** | 43 | **人口與體重**: `age`, `before_hd_weight`, `ultrafiltration`, `uf_ratio`, `dialysis_vintage_years`<br/>**溶質動力學**: `Kt_V`, `Kt_V_Gotch`, `URR_auto`, `nPCR`, `TACurea`<br/>**血液常規**: `Hbc`, `Hct`, `MCV`, `Platelet`, `WBC`, `RBC`<br/>**肝腎生化**: `Creatinine`, `Albumin`, `Total_protein`, `AST`, `ALT`, `Alkaline_P`, `Total_Bilirubin`<br/>**代謝與醣化**: `Cholesterol`, `Triglyceride`, `Glucose_AC`<br/>**含氮廢物**: `before_hd_BUN`, `after_hd_BUN`, `nextTxPreBUN`, `Uric_acid`<br/>**電解質微量**: `Na`, `K`, `P`, `PTH`, `Al`, `Fe`, `TIBC`, `Ferritin`, `Tranferrin_saturation`<br/>**透析機參數**: `BFR`, `DFR`, `HD_MSA`, `HD_ST` | `KNNImputer(k=5, weights="distance")` | `StandardScaler()` 零均值單位方差標準化 | 43 | 依病患多維生化特徵之距離動態填補連續分佈，無須吸附。 |
| **合計** | **104** | 全部候選臨床指標 | 全域 0 缺失 | 串接組成統一 `ColumnTransformer` | **143** | 特徵空間完整且符合統計物理意義 |

---

## 4. CIC 變數專案深度解析 (CIC Dialysate Calcium Resolution)

### 4.1 醫學背景與臨床問題
- 欄位定義：`CIC` 即 Dialysate Calcium Concentration（透析液鈣離子濃度，單位 $\text{mEq/L}$）。
- 臨床實務：在透析治療中，透析液鈣離子濃度係由醫療院所採購商業化預調藥水（A劑濃縮液桶）。全球與台灣臨床上普遍僅有三種固定規格：
  1. **低鈣透析液 (Low-Ca)**: $2.5\ \text{mEq/L}$（用於高血鈣、動脈血管鈣化或嚴重副甲狀腺機能亢進病人）。
  2. **標準鈣透析液 (Standard-Ca)**: $3.0\ \text{mEq/L}$（臨床最常用基準配方）。
  3. **高鈣透析液 (High-Ca)**: $3.5\ \text{mEq/L}$（用於低血鈣、副甲狀腺切除術後或骨質軟化病人）。
- 透析機無法在治療過程中任意微調配方濃度，絕不可能出現 $2.74\ \text{mEq/L}$ 或 $3.18\ \text{mEq/L}$ 等任意連續數值。

### 4.2 原始數據實證檢驗
在真實資料庫（$N=5,141$）中驗證其數值分佈：
- 非缺失值樣本數：$4,972$ 筆
- 數值分佈比率：
  - **$3.0\ \text{mEq/L}$**：$56.53\%$ ($2,906$ 筆) —— 標準配方
  - **$3.5\ \text{mEq/L}$**：$23.60\%$ ($1,213$ 筆) —— 高鈣配方
  - **$2.5\ \text{mEq/L}$**：$16.61\%$ ($854$ 筆) —— 低鈣配方
  - **其他連續值**：$0.00\%$ ($0$ 筆)！
- 缺失值：$169$ 筆 ($3.29\%$)。

### 4.3 演算法落地方案
本架構確認將 `CIC` 定義為**離散 (Discrete)** 尺度。若直接使用 KNN 填補，加權平均會輸出如 $2.83$ 等連續小數。
因此，`DiscreteConstraintTransformer` 在 KNN 填補後介入，計算歐氏最近距離：
$$\text{CIC}_{\text{imputed}} = \arg\min_{c \in \{2.5, 3.0, 3.5\}} |c - \text{CIC}_{\text{KNN}}|$$
徹底杜絕不合臨床常理的連續值產生。

---

## 5. 防外洩架構與分組驗證機制 (Anti-Leakage & Group Partitioning)

為確保模型評估具備真實世界的外部泛化效力，完全落實 [ADR-0001](file:///e:/github/MedicalAI/AGILAB_MedicalAI/docs/adr/0001-baseline-preprocessing-and-leakage-prevention.md) 與 [ADR-0002](file:///e:/github/MedicalAI/AGILAB_MedicalAI/docs/adr/0002-clean-slate-minimalist-preprocessing-and-stratified-partition.md)：

1. **嚴格病患層級切分（Patient-Level Group Partitioning）**：
   - 採用 `GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42)`。
   - 同一位病患的跨年度縱向紀錄**絕不被分割於 Train 與 Test 兩端**（零重疊）。
2. **無加工外部測試集（Uncurated Test Set）**：
   - 測試集特徵工程與標準化完全依賴訓練集所 `fit` 出之統計參數（均值、標準差、KNN 鄰居空間），嚴禁反向資訊洩漏。
   - 測試集 $1,112$ 筆無任何樣本過濾或修剪。
3. **5 折分層分組交叉驗證（5-Fold Stratified Group CV）**：
   - 採用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`。
   - 同時滿足**群組隔離（同病患不出現在不同 Fold）**與**類別平衡（各 Fold 死亡率穩定維持於 $19.1\% \pm 0.8\%$）**。

### 5 折切分詳細分佈統計：

| 折別代號 (Fold) | 樣本數 (Records) | 死亡人數 (Deceased) | 存活人數 (Surviving) | 死亡率 (Mortality) | 病患涵蓋數 (Patients) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 0** | 851 | 163 | 688 | 19.15% | 222 |
| **Fold 1** | 756 | 145 | 611 | 19.18% | 221 |
| **Fold 2** | 814 | 156 | 658 | 19.16% | 222 |
| **Fold 3** | 768 | 147 | 621 | 19.14% | 221 |
| **Fold 4** | 840 | 161 | 679 | 19.17% | 222 |
| **總計 (Train)** | **4,029** | **772** | **3,257** | **19.16%** | **1,108** |
| **測試集 (Test)** | **1,112** | **197** | **915** | **17.72%** | **277** |

---

## 6. 新舊版本架構指標對比 (Legacy vs. Clean-Slate)

| 評估維度 | 過往版本 (Legacy / ADR-0002~0005) | 當前全新版本 (Clean-Slate / feature/preprocess) | 改進效益 |
| :--- | :--- | :--- | :--- |
| **代碼行數與複雜度** | 1,139 行（充滿自定義判斷與補丁） | **532 行**（模組化、遵循 Scikit-Learn 規範） | 減少 53.3% 代碼負擔，大幅提升可維護性 |
| **訓練集樣本保留率** | 3,737 筆（刪除了 22 筆確定性 + 270 筆 PCA 離群值） | **4,029 筆（保留率 100%，零修剪）** | 保留真實病患高危臨床特徵，杜絕選擇偏差 |
| **特徵空間維度** | 184 維（膨脹且含高度共線性特徵） | **143 維**（緊湊、去共線性） | 降低過擬合風險，提升模型訓練收斂速度 |
| **數值型填補策略** | 單純 Median 填補（忽視病患個體生化關聯） | **距離加權 KNNImputer (k=5)** | 還原多維生化關聯，真實逼近個體狀態 |
| **順序/離散變數小數防護** | 無（KNN 填補後產生無意義小數） | **自研 `DiscreteConstraintTransformer`** | 確保教育程度、量表、CIC 配方 100% 遵守離散定義 |
| **CIC 處理方式** | 視為連續變數，產生不可解釋小數 | **離散尺度最近鄰吸附 $\{2.5, 3.0, 3.5\}$** | 100% 吻合透析機與濃縮液製造標準 |
| **架構紀錄文件** | 累積 5 篇衝突 ADR，大量過期 SPEC 與 REPORT | **單一清晰 ADR-0002**，徹底清理過期技術債 | 消除維護幻覺與認知負擔 |

---

## 7. 產出檔案清單與品質驗收 (Artifacts & Quality Assurance)

### 7.1 資料檔案
- [train_cleaned_rolling_3yr.parquet](file:///e:/github/MedicalAI/AGILAB_MedicalAI/data/processed/train_cleaned_rolling_3yr.parquet)：訓練集特徵矩陣（$4,029 \times 145$），內含 143 個標準化/編碼特徵、`is_death_3yr` 預後標籤與 `fold` 折別。
- [test_uncurated_rolling_3yr.parquet](file:///e:/github/MedicalAI/AGILAB_MedicalAI/data/processed/test_uncurated_rolling_3yr.parquet)：外部驗證測試集（$1,112 \times 144$），完全未加工修剪，內含 143 個轉換特徵與 `is_death_3yr` 標籤。
- [train_cv_folds.csv](file:///e:/github/MedicalAI/AGILAB_MedicalAI/data/processed/train_cv_folds.csv)：5 折交叉驗證稽核對照表（$4,029 \times 5$），具備病人 ID、年齡、折別、標籤等完整審計軌跡。

### 7.2 程式碼與測試驗收
- **前處理核心函式庫**: [`src/agilab_lib/preprocessing.py`](file:///e:/github/MedicalAI/AGILAB_MedicalAI/src/agilab_lib/preprocessing.py)
- **前處理執行腳本**: [`scripts/preprocess_data.py`](file:///e:/github/MedicalAI/AGILAB_MedicalAI/scripts/preprocess_data.py)
- **單元測試**: [`tests/test_preprocessing.py`](file:///e:/github/MedicalAI/AGILAB_MedicalAI/tests/test_preprocessing.py)
  - 測試 1: `test_dialysis_vintage_calculation` (透析年資計算正確性) —— PASS
  - 測試 2: `test_discrete_constraint_transformer_discrete_scales` (離散與順序小數截斷防護) —— PASS
  - 測試 3: `test_pipeline_fit_transform_consistency` (ColumnTransformer 擬合與轉換一致性) —— PASS
  - 測試 4: `test_quarantine_leakage_columns` (目標外洩隔離機制) —— PASS
  - 測試 5: `test_generated_parquet_datasets_integrity` (生成 Parquet 資料集完整性、無缺失值與維度驗證) —— PASS
  - **測試結果**: `5 passed in 3.79s`
- **代碼規範**: Ruff 檢查 100% 通過（`All checks passed!`）。

---

## 8. 結論與後續步驟

前處理階段已**全數完工**並通過全量實證檢驗。所有資料格式、分折架構、尺度轉換與防外洩隔離皆已達到高標準研究與工程交付規範。

**下一步就緒動作**：
隨時可啟動基準模型重訓腳本（`scripts/train_benchmark.py`），在乾淨且具備嚴格離散約束的全新特徵矩陣（145 維）上，全面評估 11 大專家模型（LightGBM, XGBoost, CatBoost, Logistic Regression, Random Forest, Extra Trees, SVM, MLP, TabNet 等）之 Out-of-Fold (OOF) 效能基準（ROC-AUC, PR-AUC, Brier Score）。
