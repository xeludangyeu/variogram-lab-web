# VARIOGRAM LAB WEB

**Public Web Edition · VARIOGRAM LAB V5 VIP · Hybrid scientific interface**

A browser-based geostatistics workspace for experimental variography, robust estimators,
seven-model AutoFit, directional anisotropy diagnostics, Ordinary/Simple Kriging and IDW,
1D depth profiles, smooth 2D maps, XYZ 3D volumes, spatial trends, balanced neighborhood
search, cross-validation, reusable projects and publication-quality exports.

> This is an independent implementation. It is not GS+ software and does not
> claim byte-for-byte equivalence with undocumented GS+ algorithms or defaults.

## Interface

The selected **Hybrid** design combines:
- Dark navy navigation/sidebar.
- Light scientific workspace with white analytical panels.
- Wide, interactive Plotly charts.
- Consistent typography, metric cards, and responsive tabs.
- Separate estimate and uncertainty displays.
- Smooth contour rendering for visualization only; numerical values are not altered.

## Main workflow

1. Upload `.DAT`/GeoEAS, `.LAS`, `.CSV`, `.TSV`, or `.XLSX`.
2. Select the data dimension: 1D Depth, 2D XY, or true 3D XYZ.
3. Explicitly map coordinate columns and the property variable.
4. Calculate experimental isotropic and directional variograms.
5. Compare seven candidate models: Linear, Spherical, Exponential, Gaussian, Matérn 3/2, Matérn 5/2, and Pure Nugget. Choose Classical, Cressie–Hawkins robust, or Dowd median experimental estimators.
6. Review AutoFit metrics, AICc/BIC diagnostics and warnings; optionally apply a manual fit.
7. Inspect directional effective ranges and approximate geometric anisotropy. Run Ordinary Kriging, Simple Kriging, or IDW with optional anisotropic distance scaling.
8. Inspect high-resolution 2D maps, smooth XYZ orthogonal slices/3D volume, trend diagnostics, and balanced sector/octant neighborhoods.
9. Run leave-one-out cross-validation with standardized-error diagnostics. Save/reopen JSON projects or export a ZIP with printable HTML report, formatted Excel workbook, high-resolution figures and CSV outputs.

## Run locally on Windows

Install Python 3.11 or newer and Git for Windows.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.

If PowerShell blocks environment activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Deploy from a public GitHub repository

1. Create an empty **Public** repository named `variogram-lab-web` on GitHub.
2. Extract this ZIP and open the `VARIOGRAM_LAB_WEB` folder in VS Code.
3. Run the Git commands in `DEPLOY_GITHUB_VI.md`.
4. Connect the repository to [Streamlit Community Cloud](https://share.streamlit.io/).
5. Set the main file path to `streamlit_app.py` and deploy.

GitHub stores source code and history. Streamlit Community Cloud runs the Python app.
GitHub Pages alone cannot execute this Python backend.

## Included automated checks

Run:

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m py_compile streamlit_app.py variogram_core.py visual_v4.py advanced_v5.py reporting_v5.py las_join_wellpath.py
```

The V5 numerical-engine and diagnostics suite uses synthetic public fixtures and checks robust estimators, Matérn effective ranges, Simple Kriging, anisotropic distance transforms, balanced neighborhoods and report exports. A Streamlit AppTest also opens the empty workspace and checks for script exceptions.
The engine suite is run before packaging. The full hosted Streamlit UI still needs a
browser smoke test after deployment.

## Scientific and engineering notes

- Porosity and permeability are property variables, not spatial coordinates.
- True 3D interpolation requires actual X, Y, and Z coordinates. The app does not
  fabricate a Z coordinate from a property column.
- A model sill, sample variance, and empirical plateau candidate are different
  quantities and are shown separately.
- AutoFit ranks models using the selected weighted objective. AICc and BIC are supplementary diagnostics based on unweighted RSS; inspect them with R², lag support, parameter warnings and geological plausibility.
- Dowd robust median semivariance is calibrated to the Gaussian-increment scale. For very large pair clouds, the estimator uses a deterministic per-lag sample cap to bound memory.
- Matérn 3/2 and Matérn 5/2 ranges are parameterized as the distance where the structured component reaches 95% of its sill.
- Simple Kriging uses the mean of the prepared sample set as its known global mean. Linear variograms do not define a finite sill and are therefore not accepted by Simple Kriging.
- Directional range summaries are approximate diagnostics from the azimuths actually calculated; they are not a joint anisotropic covariance fit. Validate the azimuth and ratio before applying them to kriging.
- A stable-looking curve does not by itself prove stationarity or isotropy.
- Visual smoothing changes display rendering only. It does not change empirical
  semivariances, fitted parameters, kriging estimates, or cross-validation values.
- Confirm units, coordinate reference system, vertical convention, duplicate
  handling, missing-value codes, and variogram assumptions before interpreting results.
- Larger XYZ grids and large pair counts can require substantial server memory/time.

## Public deployment and data privacy

This repository is prepared for public source-code sharing and includes only synthetic
examples and a blank wellpath template. **Do not commit real well, core, LAS, survey,
customer, or reservoir data to a public repository.**

A public Streamlit deployment can be opened by anyone who has the app URL. Do not
upload confidential or restricted datasets unless the data owner and your organization
explicitly approve that hosting arrangement. The app does not provide user accounts,
role-based access, or a persistent private data store.

No `LICENSE` file is included. Public visibility lets people view the repository but
does not automatically grant permission to reuse or redistribute the code. Choose a
license deliberately if you want to permit reuse.

## Project structure

```text
VARIOGRAM_LAB_WEB/
├── .github/workflows/tests.yml
├── .streamlit/config.toml
├── examples/
├── tests/
├── streamlit_app.py
├── variogram_core.py
├── visual_v4.py
├── advanced_v5.py
├── reporting_v5.py
├── CHANGELOG.md
├── las_join_wellpath.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── DEPLOY_GITHUB_VI.md
```

## Co-kriging độ rỗng và độ thấm

Mở tab **07 · CO-KRIGING** để chạy bộ XYZ tổng hợp 750 mẫu tại 30 giếng và tải CSV mẫu. Với dữ liệu riêng, tải tệp ở thanh bên rồi chọn XY hoặc XYZ và gán các trục ở tab 01. Chọn hai thuộc tính khác nhau ở tab 07. Với dữ liệu giếng, chọn cột mã giếng để giữ toàn bộ các mẫu của một giếng trong cùng tập kiểm định.

- Hai direct semivariogram dùng toàn bộ vị trí có số đo của từng biến. Cross-semivariogram cổ điển dùng các cặp vị trí có đủ cả hai thuộc tính và giữ nguyên dấu của tích gia số. Bảng lag chứa khoảng cách trung bình, số cặp và semivariance. Khi vượt 500.000 cặp ứng viên trên một đường, phần mềm chọn ngẫu nhiên 500.000 cặp không lặp với seed 42 trước khi lọc theo lag.
- Mô hình đồng vùng hóa tuyến tính (LMC) gồm nugget và một cấu trúc mũ chung. Hai ma trận 2 × 2 được khớp đồng thời bằng bình phương tối thiểu trên semivariance chuẩn hóa. Trọng số bình phương tỷ lệ với số cặp trong từng đường. Mỗi ma trận có đường chéo dương và hệ số tương quan nằm giữa −0,999 và +0,999. Range công bố là khoảng cách đạt 95% partial sill. Bảng nugget và partial sill dùng đơn vị của các thuộc tính đã chọn.
- Ordinary co-kriging sử dụng từng tập lân cận theo biến, kể cả những vị trí chỉ có số đo của một thuộc tính. Với mỗi biến đích, tổng trọng số của biến đó bằng 1 và của biến phụ bằng 0. Nugget được xử lý như biến thiên vi mô của trường tại vị trí đo. Do đó mô hình tái tạo giá trị quan sát tại một điểm đã đo. Giá trị lặp tọa độ được gộp trung bình theo từng biến, trên thang phân tích.
- Mô hình áp dụng cho trường có trung bình hằng trên lân cận, variogram chéo đối xứng và cùng miền địa chất. Các khoảng cách ngang dùng cùng thang. Hệ số Z cho phép thay đổi tỷ lệ liên tục đứng/ngang. Phải dùng cùng đơn vị chiều dài cho các trục. Khi chọn log10 cho k, dự báo, sai số và phương sai của k đều ở thang log10.
- Chuyển giữa mẫu, ước lượng và độ lệch chuẩn cho từng biến. Với XYZ, kéo xoay ba mặt cắt và di chuyển lớp Z. Phần mềm tính thể tích trên lưới đều trong bao lồi. CSV giữ giá trị trống bên ngoài bao lồi. Các ô trong bao lồi vẫn có thể ở xa giếng.
- Kiểm định giữ lại khoảng 20% số giếng (hoặc vị trí), ẩn cả hai biến rồi khớp lại LMC trên tập huấn luyện. Ordinary kriging dùng cùng variogram biên và lân cận của biến đích để đánh giá riêng tác động của thông tin chéo. Đây là một lần chia cố định. So sánh RMSE, MAE và ME trong từng thuộc tính và trên cùng thang. Nút tải ở tab 07 xuất lưới, mô hình, bảng lag cùng bảng kiểm định nếu đã chạy.

Tham khảo phương pháp LMC và variogram chéo trong [gstat](https://r-spatial.github.io/gstat/reference/fit.lmc.html).

## Chia lưới nội suy XY và XYZ

Ở tab 04 và tab 07, chọn **Thủ công** để nhập số nút cho từng trục, hoặc **Tự động** để đề xuất lưới từ khoảng cách lấy mẫu. Ứng dụng hiển thị tổng số nút, số ô và bước lưới thực tế theo đơn vị tọa độ. Tab 07 còn cho biết số nút có kết quả bên trong bao lồi và xuất hình học lưới vào model.json.

Với trục có chiều dài L và N nút gồm cả hai đầu, bước thực tế bằng L/(N−1). Lưới XYZ có Nx·Ny·Nz nút và (Nx−1)(Ny−1)(Nz−1) ô. Số lớp lag dùng cho variogram là một tham số riêng.

Chế độ tự động lấy bước mục tiêu ngang bằng một nửa trung vị khoảng cách XY tới vị trí lân cận gần nhất. Khi có mã giếng ở tab 07, mỗi giếng được đại diện bởi tọa độ XY trung vị. Bước Z mục tiêu dùng trung vị khoảng cách giữa các cao độ liên tiếp trong từng giếng; khi thiếu mã giếng, sử dụng các lớp Z lặp hoặc số khoảng đứng xấp xỉ căn bậc ba số mẫu trừ 1. Số nút đề xuất là ceil(L/bước mục tiêu)+1, giới hạn theo kích thước lưới mà giao diện hỗ trợ. Đây là gợi ý hình học ban đầu; có thể kiểm tra độ nhạy bằng cách đổi lưới thủ công.

Bộ XYZ tổng hợp 750 mẫu, tọa độ X_m/Y_m/TVDSS_m và nhóm Well_ID: lưới thủ công mặc định 12×12×12; tự động 23×16×25. Chọn “Xem ảnh 3D tĩnh” nếu trình duyệt thiếu WebGL.
