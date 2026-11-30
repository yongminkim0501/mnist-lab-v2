# 과제 - 신경망을 이용한 손글씨 숫자 인식 

딥러닝 프레임워크 없이 NumPy로 2층 신경망의 핵심 계산을 직접 구현하는 교육용 과제입니다.

목표는 MNIST 정확도 경쟁이 아닙니다. 다음 흐름을 코드, 수식, 배열 shape으로 설명하고 핵심 forward/backward 계산을 직접 작성하는 것이 목표입니다.

```text
입력 -> Affine -> ReLU -> Affine -> logits -> Softmax + Cross Entropy
     <-   dx   <-  dx  <-   dx   <- gradient

Forward -> Loss -> Backward -> Update
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - 신경망을 이용한 손글씨 숫자 인식」을 먼저 읽으세요.

## 빠른 시작

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

pytest tests/ -v
python tools/selfcheck.py --day 1
```

처음 전체 테스트가 실패하는 것은 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\mnist-lab
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

`mnist_lab.ipynb`를 Colab에서 열고 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/mnist-lab`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_mnist.py`가 MNIST를 `data/mnist.npz`에 저장합니다. 노트북이나 `load_mnist()`를 처음 실행할 때도 파일이 없으면 자동으로 내려받습니다. `data/mnist.npz`는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

## 발표 전 핵심 개념 Q&A (구현 배경 & 원리)

함수별 코드를 보기 전에, 2층 신경망이 **왜 이런 구조와 규칙으로 동작하는지** 핵심 질문 중심으로 정리했습니다.

### 1. 입력 데이터와 신경망 구조 (`784 → 128 → 10`)

- **Q. 왜 입력 이미지가 `28×28`(784픽셀)인가요? `30×30` 같은 다른 크기는 안 되나요?**
  - 신경망 원리상 `30×30`(900픽셀) 등 어떤 크기든 가능합니다(`W1`의 입력 차원만 바뀌고 계산 방식은 동일).
  - `28×28`인 이유는 1998년 MNIST 데이터셋이 글자(20×20) + 양쪽 여백(4px씩) 규격으로 만들어진 뒤 표준 벤치마크 관습으로 굳어졌기 때문입니다.

- **Q. `784칸 → 128칸 → 10칸`은 그림 크기를 작게 축소하는 건가요?**
  - 그림을 좁히는 것이 아니라 **정보를 단계적으로 요약하는 과정**입니다.
  - 추리물에 비유하면 **784개 픽셀(현장 사진)**에서 **128개 중간 특징 점수(단서)**를 뽑아낸 뒤, 이를 종합해 **0~9 숫자별 최종 점수 10개(용의자 10명의 의심 점수)**를 매기는 구조입니다.

- **Q. 학습이 진행되면 `784 → 128 → 10` 구조도 변하나요?**
  - 아니요. 칸의 개수(`784 → 128 → 10`)라는 **그릇의 크기는 고정**되어 있습니다.
  - 학습 중에 계속 바뀌는 것은 그 안에 담긴 약 10만 개의 파라미터 숫자들(`W1, b1, W2, b2`)뿐입니다.

### 2. 예측하기 (`Forward`): `Affine`과 `ReLU`

- **Q. 곱하기(`x @ W`), 더하기(`+ b`), 음수 막기(`ReLU`) 중 하나라도 빠지면 어떻게 되나요?**
  - **곱하기(`x @ W`) 없음**: 784개 픽셀을 조합해 특징 점수로 바꾸는 것 자체가 불가능합니다.
  - **더하기(`+ b`) 없음**: 뉴런이 켜지는 기준선(문턱값)을 조절할 수 없어 모든 계산이 원점(0)에 묶입니다.
  - **음수 막기(`ReLU`) 없음**: 곱하기와 더하기만 겹치면 100층을 쌓아도 수학적으로 1층짜리 직선 식(`ax + b`)과 같아져 복잡한 손글씨 패턴을 구분할 수 없습니다.

- **Q. 왜 곱하기와 더하기를 따로 두지 않고 `Affine` 한 함수에 묶었나요?**
  - 수학적으로 `x1w1 + x2w2 + ... + b` (`x @ W + b`) 전체가 **아핀 변환(Affine Transformation)**이라는 하나의 기능 단위이기 때문입니다.
  - 신경망에서 `W`와 `b`는 항상 한 쌍으로 움직이고, 묶어 처리하는 편이 코드 관리와 연산 속도 면에서도 효율적입니다.

- **Q. `ReLU`는 음수를 0으로 막을 뿐인데, 왜 곡선(복잡한 경계)을 만들 수 있나요?**
  - `ReLU` 1개는 0에서 한 번 꺾인 선(`_/`)을 만듭니다. 여기에 `+ b`(꺾이는 위치)와 `W`(기울기·방향)가 다른 128개의 꺾인 직선 조각을 합치면, 마치 수많은 직선 조각을 이어 원을 그리듯 **복잡한 곡선(구간별 선형 함수)**을 근사할 수 있습니다.
  - 결과적으로 학습 과정에서 사고와 무관한 지나가는 차(관련 없는 정보)는 음수로 밀려 `0`으로 무시되고, 핵심 특징만 양수로 통과하게 됩니다.

- **Q. `ReLU`는 왜 Forward에서 `mask`를 저장해 두고 Backward에 다시 쓰나요?**
  - Forward 때 0 이하로 막았던 **똑같은 칸 번호**를 `mask`에 기록해 둡니다(원본 보호를 위해 복사본 수정).
  - 이미 0으로 차단되어 최종 결과에 영향을 주지 않은 칸은 틀린 책임도 `0`이므로, Backward 때 거꾸로 돌아오는 오차 신호도 같은 `mask` 위치에서 `0`으로 차단합니다.

### 3. 채점하기 (`Loss`)와 지도 학습

- **Q. 정답지(`y_train`)를 미리 제공하는데, 왜 굳이 채점하기 함수(`SoftmaxWithLoss`)가 필요한가요?**
  - 단순 O/X만으로는 가중치를 얼마나 고쳐야 할지 알 수 없습니다.
  - 채점하기 함수는 **① 얼마나 심하게 틀렸는지 연속적인 오차(`Loss`)를 계산**하고, **② 역전파에서 각 숫자 점수를 어느 방향으로 고칠지 수정 신호(`예측 확률 - 정답`)를 만드는 출발점** 역할을 합니다.

- **Q. `Loss`는 어떤 기준으로 계산되며, 왜 `0`에 가깝게 줄이려 하나요?**
  - 공식 명칭은 **교차 엔트로피 손실(Cross-Entropy Loss)**이며, 정답 확률 `p`에 대해 `-ln(p)`로 계산합니다.
  - 단순 뺄셈(`1 - p`)과 달리 정답 확률이 낮아질수록 손실이 폭발적으로 커져(96% → `0.04`, 52% → `0.65`, 10% → `2.30`), 크게 틀린 문제를 더 강하게 수정하게 만듭니다.
  - `Loss = 0`이 곧 정답 확률 100%를 뜻하므로, `Loss`를 0에 가깝게 줄이는 것이 곧 정답률을 높이는 과정입니다.

### 4. 가중치 수정 (`SGD`)과 반복 학습

- **Q. `SGD`는 무엇이고, 왜 `params[key] -= ...`처럼 제자리 수정(in-place)을 해야 하나요?**
  - **SGD(확률적 경사 하강법)**는 6만 장을 무작위 미니배치(128장)로 나누어, `Loss`가 줄어드는 방향(기울기 반대 방향)으로 가중치를 `lr`(학습률)만큼 조금씩 이동시키는 규칙입니다.
  - `Affine` 레이어와 `params` dict는 **같은 배열 객체를 공유**하므로 `=`로 새 배열을 대입하면 레이어가 예전 값을 계속 보게 됩니다. 반드시 `-=`로 원래 메모리 안의 값을 직접 고쳐야 학습이 반영됩니다.

- **Q. 왜 틀린 문제만 골라 다시 학습하지 않고, 매 epoch마다 6만 장 전체를 카드처럼 다시 섞어 푸나요?**
  - ① **까먹기 방지(치명적 망각)**: 모든 숫자가 같은 가중치를 공유하므로 틀린 숫자만 집중 수정하면 잘 맞히던 숫자를 틀리게 됩니다.
  - ② **자동 가중 반영**: 이미 맞힌 문제는 수정 신호(`예측 - 정답`)가 거의 `0`이고, 틀린 문제의 신호가 훨씬 크므로 자연스럽게 틀린 문제 위주로 수정됩니다.
  - ③ **노이즈 방어**: 끝까지 틀리는 이상한 글씨(노이즈)에 과적합되는 것을 막아줍니다.
  - *(참고: 틀린·어려운 샘플을 골라 집중 학습하는 기법은 **Hard Example Mining**이라 하며, 자율주행 보행자 탐지나 흐린 번호판 OCR처럼 데이터가 극도로 불균형하거나 마지막 1~2% 오차를 잡아야 할 때 활용됩니다.)*

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | `src/layers.py` | `Affine.forward` |
| 1 | `src/activations.py` | `ReLU.forward` |
| 1 | `src/losses.py` | `SoftmaxWithLoss.forward` |
| 2 | `src/losses.py` | `SoftmaxWithLoss.backward` |
| 2 | `src/activations.py` | `ReLU.backward` |
| 2 | `src/layers.py` | `Affine.backward` |
| 3 | `src/optimizers.py` | `SGD.update` |
| 3 | `src/training.py` | `train()`의 Forward, Loss, Backward, Update 연결 |

`TwoLayerNet`, 데이터 처리, 미니배치, Adam, BatchNorm, Dropout, gradient check, 평가와 그래프 코드는 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

## 구현한 함수 동작 및 진행 흐름

### 전체 실행 흐름 (1 미니배치 기준)

```text
train() [지휘자: epochs 반복 → 128장씩 미니배치 분할]
 ├─ ① Forward  : x (B, 784) → Affine1 (B, 128) → ReLU (B, 128) → Affine2 → logits (B, 10)
 ├─ ② Loss     : SoftmaxWithLoss.forward(logits, y) → 확률 변환 + 평균 손실(scalar)
 ├─ ③ Backward : SoftmaxWithLoss.backward() → Affine2 → ReLU → Affine1 (grads 채우기)
 └─ ④ Update   : SGD.update(params, grads) → 가중치 제자리 수정(-=)
```

### 함수별 역할과 핵심 코드 흐름

1. **`train()` (`src/training.py`) — 전체 학습 지휘자**
   - 바깥 루프(`epochs`): 6만 장 전체를 몇 바퀴 돌지 반복하고, 매 epoch 평균 loss를 `loss_history`에 기록합니다.
   - 안쪽 루프(`iterate_minibatches`): 데이터를 무작위로 섞어 128장씩 꺼낸 뒤 **① 예측(`model.forward`) → ② 채점(`criterion.forward`) → ③ 역전파(`criterion.backward` → `model.backward`) → ④ 수정(`optimizer.update`)** 4단계를 순서대로 실행합니다.

2. **`Affine` (`src/layers.py`) — 점수 계산기 (`784 → 128`, `128 → 10`)**
   - `forward(x)`: 역전파에 쓸 입력 `self.x`를 저장하고 `x @ self.W + self.b`를 반환합니다.
   - `backward(dout)`:
     - `self.dW = self.x.T @ dout` (가중치 수정 방향, `W`와 같은 shape)
     - `self.db = np.sum(dout, axis=0)` (배치 전체의 편향 기울기 합산, `b`와 같은 shape)
     - `dx = dout @ self.W.T` (앞 층으로 넘길 오차 신호, `x`와 같은 shape)

3. **`ReLU` (`src/activations.py`) — 음수 차단 스위치**
   - `forward(x)`: `x <= 0` 위치를 `self.mask`에 저장하고, 복사본(`x.copy()`)에서 해당 위치만 `0`으로 바꿔 반환합니다.
   - `backward(dout)`: 복사본(`dout.copy()`)에서 저장해 둔 `self.mask` 위치의 기울기를 `0`으로 차단해 앞 층으로 전달합니다.

4. **`SoftmaxWithLoss` (`src/losses.py`) — 채점관 (확률 변환 + 손실 계산)**
   - `forward(logits, y_true)`:
     - overflow 방지를 위해 행별 최댓값을 뺀 뒤(max-shift) `exp`와 행별 합으로 나눠 확률(`self.y_prob`)을 계산합니다.
     - 정답 클래스 확률만 뽑아 `np.clip(..., 1e-7, 1.0)`으로 보호한 뒤 평균 교차 엔트로피 손실 `-np.mean(np.log(...))`을 반환합니다.
   - `backward()`:
     - `self.y_prob.copy()`에서 정답 위치만 `1`을 빼고 `batch_size`로 나눠 `(확률 - 정답 one-hot) / batch_size`를 역전파 출발 신호로 반환합니다.

5. **`SGD.update()` (`src/optimizers.py`) — 가중치 수정 담당자**
   - 모든 파라미터(`W1, b1, W2, b2`)에 대해 `params[key] -= self.lr * grads[key]`로 **제자리(in-place) 갱신**합니다.
   - `TwoLayerNet.params`와 `Affine` 레이어가 같은 배열 객체를 공유하므로 `-=`를 사용해야 레이어에 수정이 즉시 반영됩니다.

## 3일 진행

| Day | 주제 | 주요 검증 |
| ---: | --- | --- |
| 1 | Forward, logits, loss | 작은 배열 값, shape, 초기 loss |
| 2 | Backward와 chain rule | backward 실제 값, gradient check |
| 3 | SGD와 end-to-end 학습 | Synthetic Smoke, 전체 테스트, MNIST baseline 1회 |

- 정확도 임계값과 learning-rate·optimizer·hidden-size 비교는 필수가 아닙니다.
- 테스트를 빨리 통과했다면 추가 실험보다 수식, shape, 중간값, gradient 흐름을 먼저 설명하세요.
- 실제 MNIST에서는 고정 baseline을 한 번 실행해 loss 감소와 관찰 정확도만 기록합니다.

## AI 활용

AI는 수식과 shape 설명, NumPy API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 배열, 단위 테스트, gradient check 중 하나로 직접 검증하고 `LEARNING_LOG.md`와 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

다음을 모두 완료하면 과제를 마친 것입니다.

- 전체 테스트와 gradient check 통과
- Synthetic Smoke에서 loss 감소와 parameter 변화 확인
- MNIST baseline 1회 실행과 loss 변화 기록
- `REPORT.md`와 AI·참고 기록 작성
- 핵심 계산을 코드 없이 수식과 shape으로 설명

높은 정확도나 여러 설정 실험은 완료 기준이 아닙니다.
