# 1. 資料來源：本次使用資料來源於TriNetx
# 2. 研究目標：透過2個cohort 的資料來訓練LSTM這個AI模型後，在計算平均絕對誤差(Mean Absolute Error, MAE)和均方根誤差(Root Mean Square Error, RMSE)的準確度。
# 3. 分析：
    (1)匯入資料
    (2)載入套件
    (3)檢查資料缺失並進行填補
    (4)計算出兩個cohort的MAE和RMSE並與Naïve計算出的MAE和RMSE 
       來比較差異
    (5)繪製出訓練歷史圖以觀察訓練效果以及存活曲線圖
# 4.名詞解釋：
    (1) Naive（樸素基準模型，Naive Baseline / Persistence Model）在時間訓
        練模型中，是一個「完全不做複雜計算、只拿上一個時間點的數值當作下一個
        預測值」的極簡對照組，因此本次模型預測使用Naive計算出的MAE和RMSE來當
        作對照組。
# 5.Python的程式碼：(編寫過程有使用Chapgpt)




