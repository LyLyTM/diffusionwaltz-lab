# diffusionwaltz-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**Diffusion Waltz** trên không gian trạng thái hữu hạn: proposal kiểu
SDEdit làm nhiễu–khử nhiễu, sửa bằng Metropolis–Hastings (MH) để lấy mẫu
đúng posterior mà không đánh giá mật độ prior, và conditional noising
đưa quan sát vào proposal vẫn giữ exact.

Lấy cảm hứng từ abstract của *Diffusion Waltz: MCMC Posterior Sampling
with Diffusion Priors in Three Steps* (arXiv:2612.40150, nộp 24/12/2026).
Lab chỉ đọc abstract nên **không tái lập** phương pháp diffusion liên tục
hay số liệu gốc; mọi mô hình dưới đây do lab tự hình thức hoá để kiểm
chứng exact các cơ chế mà abstract khẳng định.

## Mô hình

Prior `pi` trên tập hữu hạn `X`, likelihood `L >= 0`, posterior
`w(x) ∝ pi(x) L(x)`. Proposal: làm nhiễu `z ~ N(.|x)`, khử nhiễu
`y ~ D(.|z)`, tức `Q(y|x) = Σ_z N(z|x) D(y|z)`, rồi chấp nhận theo MH.

Ba sự thật trung tâm, đều kiểm exact trong lab:

1. **Denoiser Bayes ngược exact** `D(y|z) = pi(y) N(z|y) / m(z)` làm `Q`
   reversible theo prior: `pi(x) Q(y|x) = pi(y) Q(x|y)`. Do đó acceptance
   MH cho posterior rút gọn thành `alpha = min(1, L(y)/L(x))` — mật độ
   prior không bao giờ phải đánh giá (tương tự pCN).
2. **Denoiser của prior sai `pi'`** làm chuỗi dừng đúng tại posterior của
   prior sai, `∝ pi'(x) L(x)`: exactness không cứu được prior mismatch,
   nó chỉ chuyển sai lệch thành dạng sạch nhất có thể.
3. **Conditional noising**: nghiêng bước làm nhiễu theo quan sát,
   `z|x ∝ N(z|x) a(z)`, giữ denoiser exact. Khi đó
   `pi(x) Q(y|x) / (pi(y) Q(x|y)) = A(y)/A(x)` với
   `A(x) = Σ_z N(z|x) a(z)` không chứa `pi`, nên
   `alpha = min(1, L(y) A(x) / (L(x) A(y)))` vẫn exact và không cần prior.
   Quên hệ số `A` thì bias lớn (xem dưới).

## Phát hiện chính (benchmark 10 bảng, ~7 giây)

- **Exactness là đẳng thức, không phải xấp xỉ**: census 30 prior/kernel
  hữu tỉ ngẫu nhiên (n=3..6), lỗi detailed balance lớn nhất = 0 exact;
  phân phối dừng giải exact bằng khử Gauss `Fraction` trùng posterior.
- **Prior sai ⇒ posterior sai, sạch**: denoiser dựng từ `pi'` cho
  stationary đúng `pi'L` (đẳng thức exact), TV tới posterior thật 0,2222
  trong ví dụ census. Conditional noising cũng không sửa được điều này.
- **Denoiser không hoàn hảo**: trộn `delta` nhiễu đều vào denoiser làm
  bias TV gần tuyến tính theo `delta` (0,0088 tại 1/20 → 0,0864 tại 1/2,
  tỉ số bias/delta ≈ 0,173–0,177); MH đầy đủ (cần tỉ lệ prior) xoá bias
  về 0 — cái giá của việc không đánh giá prior là phải tin denoiser.
  Denoiser temperature luỹ thừa 2/3/4 bias TV 0,157/0,272/0,344: làm sắc
  denoiser nguy hiểm hơn trộn nhiễu nhiều.
- **Mức nhiễu eps** (bit d=4): acceptance/ESJD/TV20 cải thiện đơn điệu tới
  `eps=1/2`, nơi proposal thành lấy mẫu prior độc lập exact (mọi hàng của
  Q bằng pi; `eps=0` thì Q là identity). ESJD tốt nhất tại eps=1/2 ở mọi
  d=2..6 với L=4^Σbit, acceptance chỉ giảm nhẹ 0,300→0,258 khi d tăng —
  trong mô hình hữu hạn này không có optimum nội tại kiểu pCN liên tục,
  vì proposal prior độc lập đã là giới hạn tốt nhất của họ kernel lật bit.
- **Conditional noising thắng lớn và bão hoà**: `a(z)=L(z)^beta`,
  beta=0→2→6: acceptance 0,354→0,612→0,656, ESJD 0,570→1,065→1,158,
  TV sau 20 bước 8,0e-3→1,4e-9→1,8e-12, detailed balance vẫn 0 exact.
  Nhưng quên hệ số hiệu chỉnh A thì bias TV 0,193 (beta=1) tới 0,293
  (beta=6) — phần "giữ exact" nằm trọn ở hệ số đó.
- **Nghiêng sai hướng vẫn exact**: `a(z)=1/L(z)^2` giữ DB=0 nhưng
  acceptance tụt 0,612→0,152, ESJD 1,065→0,259. Exactness bền theo lựa
  chọn `a`, hiệu quả thì không.
- **Exact ≠ trộn được**: ràng buộc cứng hai cụm tách rời {1,2}/{6,7} với
  nhiễu cục bộ ±1 cho P(qua cụm)=0 exact — chuỗi không tối giản, kẹt cụm
  vĩnh viễn dù detailed balance hoàn hảo. Độ rộng nhiễu quyết định:
  prior hai mode + likelihood nghiêng mode phải, TV30 = 0,933 (base=1/16)
  → 0,847 (1/2) → 0,000 (base=1, nhiễu toàn cục). Support của proposal là
  support của N∘D; denoiser exact không mở rộng được nó.
- So với random-walk MH lật 1 bit (cần tỉ lệ prior): acceptance cao hơn
  (0,600 so 0,354) nhưng ESJD tương đương (0,600 so 0,570 tại eps=1/5,
  0,720 tại eps=1/2) — waltz đổi acceptance lấy bước nhảy xa và 0 lần
  đánh giá mật độ prior.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test
python3 benchmarks/bench.py             # 10 bảng
```

## Cấu trúc

- `diffusionwaltz/core.py` — denoiser Bayes ngược, proposal thường/conditional,
  ba acceptance (likelihood-only, conditional-A, MH đầy đủ), stationary exact,
  TV/acceptance/ESJD, mô hình bit sản phẩm và kernel đường thẳng.
- `tests/test_diffusionwaltz.py` — 16 test exact.
- `benchmarks/bench.py` — 10 bảng số liệu trên.

## English summary

Exact finite-state simulation (rational arithmetic, stdlib only) of the
Diffusion Waltz mechanism from arXiv:2612.40150 (abstract only; no
reproduction of the original method or numbers). With an exact Bayes-reverse
denoiser the noising–denoising proposal is prior-reversible, so the MH
acceptance collapses to a likelihood ratio and the prior density is never
evaluated. A denoiser built from a wrong prior samples exactly the wrong
prior's posterior. Conditional noising (tilting the noising step by an
observation factor) stays exact via a prior-free correction factor A(x);
forgetting it biases TV by up to 0.29. Exactness does not imply mixing:
local noise cannot cross separated feasible clusters at all.

## Giấy phép

MIT — xem `LICENSE`.
