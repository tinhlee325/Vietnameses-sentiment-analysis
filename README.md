# Sentiment Analysis Project

Project Machine Learning phân tích cảm xúc bình luận sản phẩm thành ba nhãn:

- `positive`: tích cực
- `neutral`: trung lập
- `negative`: tiêu cực

Hệ thống sử dụng nội dung `comment` làm đầu vào. Các cột `rating` và
`mat_hang` được giữ trong dataset để thống kê nhưng chưa được dùng làm đặc
trưng huấn luyện.

## Kiến trúc project

Project được chia thành ba khu vực chính:

```text
sentiment_ai_project/
|-- frontend/
|   |-- templates/
|   |   `-- index.html
|   `-- static/
|       |-- style.css
|       `-- script.js
|
|-- backend/
|   |-- controllers/
|   |   `-- sentiment_controller.py
|   |-- services/
|   |   `-- sentiment_service.py
|   |-- models/
|   |   |-- sentiment_model.py
|   |   |-- naive_bayes.pkl
|   |   |-- logistic_regression.pkl
|   |   `-- svm.pkl
|   |-- utils/
|   |   `-- text_preprocessing.py
|   `-- app.py
|
|-- ai/
|   |-- data/
|   |   |-- comments.csv
|   |   `-- teencode_merged.csv
|   |-- data_utils.py
|   `-- train_model.py
|
|-- main.py
|-- app.py
|-- wsgi.py
|-- requirements.txt
`-- README.md
```

### Vai trò

- `frontend`: giao diện HTML, CSS và JavaScript.
- `backend/controllers`: nhận request, kiểm tra dữ liệu đầu vào và trả JSON.
- `backend/services`: xử lý nghiệp vụ dự đoán cảm xúc.
- `backend/models`: cấu hình, tải và sử dụng ba model đã huấn luyện.
- `backend/utils`: tiền xử lý văn bản dùng chung khi train và predict.
- `ai`: dataset, kiểm tra dữ liệu, huấn luyện và đánh giá mô hình.
- `main.py`: menu chính để train, predict hoặc mở web.
- `wsgi.py`: chạy ứng dụng bằng máy chủ Waitress.

### Luồng dự đoán

```text
Frontend
  -> Controller
  -> Sentiment Service
  -> Text Preprocessing
  -> TF-IDF + Model
  -> JSON Result
  -> Frontend
```

### Đóng gói TF-IDF và model

Mỗi file `.pkl` là một Scikit-learn Pipeline gồm TF-IDF và thuật toán phân
loại tương ứng. Cách đóng gói này tránh dùng nhầm vectorizer giữa các model
và giúp việc triển khai dự đoán đơn giản hơn.

## Cài đặt

```powershell
pip install -r requirements.txt
```

## Dataset

Dataset chính:

```text
ai/data/comments.csv
```

Các cột bắt buộc:

```csv
comment,label
"Sản phẩm rất tốt",positive
```

Các cột `rating` và `mat_hang` có thể được giữ thêm trong file.

Từ điển teencode:

```text
ai/data/teencode_merged.csv
```

## Huấn luyện

Chạy trực tiếp:

```powershell
python ai/train_model.py
```

Hoặc chạy menu chính:

```powershell
python main.py
```

Quá trình train sử dụng TF-IDF unigram và bigram, sau đó huấn luyện riêng:

1. Naive Bayes
2. Logistic Regression
3. Linear SVM

Các model được lưu tại:

```text
backend/models/
```

## Chạy web

```powershell
python main.py
```

Chọn chức năng mở web hoặc chạy Waitress trực tiếp:

```powershell
python wsgi.py
```

Địa chỉ mặc định:

```text
http://127.0.0.1:5000
```

## API

```http
POST /api/predict/naive_bayes
POST /api/predict/logistic_regression
POST /api/predict/svm
Content-Type: application/json
```

Ví dụ body:

```json
{
  "comment": "Sản phẩm rất tốt, giao hàng nhanh"
}
```

API trả về tên model, comment sau tiền xử lý và nhãn cảm xúc dự đoán.
