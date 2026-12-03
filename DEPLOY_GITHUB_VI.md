# HƯỚNG DẪN ĐƯA VARIOGRAM LAB WEB LÊN GITHUB PUBLIC

Repository dự kiến: `https://github.com/xeludangyeu/variogram-lab-web`

## A. Tạo repository trên GitHub

1. Đăng nhập GitHub bằng tài khoản của bạn.
2. Bấm dấu **+** ở góc trên bên phải → **New repository**.
3. Repository name: `variogram-lab-web`.
4. Description: `Browser-based spatial geostatistics platform: variogram, AutoFit, anisotropy, kriging and XYZ 3D`.
5. Chọn **Public**.
6. Không chọn Add a README, .gitignore hoặc License vì bộ mã nguồn đã có sẵn các tệp này.
7. Bấm **Create repository**.

## B. Giải nén và mở bằng VS Code

1. Tải ZIP `VARIOGRAM_LAB_WEB_PUBLIC_HYBRID_GITHUB.zip`.
2. Giải nén vào một thư mục dễ tìm, ví dụ `D:\Projects\`.
3. Trong VS Code chọn **File → Open Folder**.
4. Chọn đúng thư mục `VARIOGRAM_LAB_WEB` (thư mục có `streamlit_app.py` và `requirements.txt`).
5. Chọn **Terminal → New Terminal**.

Kiểm tra Git:

```powershell
git --version
```

Nếu không nhận lệnh `git`, cài Git for Windows rồi mở lại VS Code:
https://git-scm.com/download/win

## C. Đẩy mã nguồn lên GitHub

Chạy từng lệnh theo thứ tự trong terminal VS Code:

```powershell
git init
git add .
git status
git commit -m "Initial public release of VARIOGRAM LAB WEB"
git branch -M main
git remote add origin https://github.com/xeludangyeu/variogram-lab-web.git
git push -u origin main
```

Nếu Git yêu cầu danh tính ở lần commit đầu tiên, cấu hình tên/email Git:

```powershell
git config --global user.name "Your GitHub Name"
git config --global user.email "Your GitHub noreply email"
```

Sau đó chạy lại lệnh `git commit`.

Nếu terminal báo `remote origin already exists`, dùng:

```powershell
git remote set-url origin https://github.com/xeludangyeu/variogram-lab-web.git
git push -u origin main
```

Nếu báo `src refspec main does not match any`, hãy kiểm tra đã chạy `git add .` và `git commit` thành công chưa.

Khi Git yêu cầu xác thực, hoàn tất đăng nhập trong cửa sổ trình duyệt/Git Credential Manager. Không dán Personal Access Token vào file mã nguồn hoặc README.

## D. Kiểm tra repository public

Mở:

https://github.com/xeludangyeu/variogram-lab-web

Kiểm tra ở thư mục gốc phải nhìn thấy:
- `streamlit_app.py`
- `variogram_core.py`
- `visual_v4.py`
- `las_join_wellpath.py`
- `requirements.txt`
- `.streamlit/config.toml`
- `examples/`
- `tests/`

Không tải dữ liệu giếng thực tế lên repository public.

## E. Triển khai website bằng Streamlit Community Cloud

1. Mở https://share.streamlit.io/.
2. Chọn **Continue with GitHub**.
3. Cấp quyền truy cập repository `variogram-lab-web` nếu được yêu cầu.
4. Chọn **Create app**.
5. Repository: `xeludangyeu/variogram-lab-web`.
6. Branch: `main`.
7. Main file path: `streamlit_app.py`.
8. Chọn **Deploy**.

Sau khi triển khai, Streamlit cung cấp URL dạng:

`https://<ten-ung-dung>.streamlit.app`

Mở URL để kiểm tra tải trang, upload file synthetic, chạy variogram, AutoFit và kiểm tra các tab. Tên miền cụ thể được Streamlit cấp tại thời điểm triển khai.

## F. Cập nhật phiên bản sau này

Sau khi chỉnh sửa mã nguồn trong VS Code:

```powershell
git add .
git commit -m "Improve variogram plots and interface"
git push
```

Streamlit Community Cloud sẽ phát hiện commit mới và cập nhật ứng dụng.

## G. Bảo mật dữ liệu

Repository là **Public** và ứng dụng Streamlit cũng có thể được mở công khai. Chỉ dùng dữ liệu synthetic hoặc dữ liệu đã được cho phép chia sẻ. Không commit dữ liệu giếng, LAS, core, wellpath survey, tài liệu khách hàng, mật khẩu hoặc token.
