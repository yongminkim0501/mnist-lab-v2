# Top-down 학습 가이드 (Day 1~3)

전체 흐름을 위에서부터 내려가며 이해한 뒤 TODO를 채우도록 짠 순서입니다.
과제 규칙(AI로 TODO 구현 코드를 만들지 않음)에 따라 **TODO의 정답 코드는 들어 있지 않습니다.**
수식, shape, 손계산, 그리고 지금 상태에서도 돌아가는 탐색 실습만 담았습니다.

읽는 방법: Level 0 → 4 순서로 내려가세요. 각 Level에서는 세 가지만 확인합니다.

1. 이 부품은 **무엇을 받아서 무엇을 돌려주는가** (입력·출력 shape)
2. **누가 이 부품을 부르는가** (호출 관계)
3. **이미 제공된 것**과 **내가 채울 TODO**는 각각 어디인가

구현은 이해가 끝난 뒤 맨 아래 "구현 순서"에 따라 Day 순서로 합니다.

---

## 준비: 실행 환경

이 PC에는 uv로 만든 Python 3.12 가상환경 `.venv`가 있습니다(`.gitignore`에 포함). 프로젝트 루트에서 실행합니다.

```powershell
.venv\Scripts\python.exe -m pytest tests/ -q
.venv\Scripts\python.exe tools/selfcheck.py --day 1
```

`.venv\Scripts\Activate.ps1`로 활성화하면 README처럼 `python`, `pytest`만 써도 됩니다.
지금은 TODO가 비어 있으므로 **36개 테스트가 모두 실패하는 것이 정상**입니다.

---

## 전체 지도: 누가 누구를 부르는가

```text
mnist_lab.ipynb (cell 26: MNIST baseline)   /   tests/test_training_smoke.py
└─ train()                                  src/training.py:39     ← TODO (Day 3) 네 단계 연결
   ├─ iterate_minibatches()                 src/training.py:17     제공
   │
   ├─ ① Forward   model.forward(x, train=True)       src/network.py:83   제공
   │               └─ for layer in layers: layer.forward(...)
   │                   ├─ Affine.forward               src/layers.py:40      ← TODO (Day 1)
   │                   ├─ ReLU.forward                 src/activations.py:26 ← TODO (Day 1)
   │                   └─ Affine.forward               (같은 클래스, 두 번째 층)
   │
   ├─ ② Loss      criterion.forward(logits, y)        src/losses.py:29      ← TODO (Day 1)
   │
   ├─ ③ Backward  criterion.backward()                src/losses.py:55      ← TODO (Day 2)
   │              model.backward(dout)                src/network.py:102  제공
   │               └─ for layer in reversed(layers): layer.backward(...)
   │                   ├─ Affine.backward              src/layers.py:55      ← TODO (Day 2)
   │                   ├─ ReLU.backward                src/activations.py:40 ← TODO (Day 2)
   │                   └─ Affine.backward
   │               → model.grads 를 채움
   │
   └─ ④ Update    optimizer.update(params, grads)     src/optimizers.py:29  ← TODO (Day 3) SGD
```

TODO는 8개이고, 나머지 뼈대(모델 조립, 미니배치, gradient check, 평가, Adam)는 모두 제공됩니다.
즉 **위에서 내려오는 길은 이미 다 깔려 있고, 길 끝의 부품만 비어 있는 구조**입니다.

---

## Level 0. 목표: 무엇을 만드는가

- 입력: 28×28 손글씨 이미지를 펼친 784개 숫자 (0~1)
- 출력: 숫자 0~9 각각의 점수 10개(logits). 가장 큰 점수가 예측
- 학습: loss(얼마나 틀렸는지)를 줄이는 방향으로 W, b를 조금씩 고치는 것
- 완료 기준: `python tools/selfcheck.py --all` 통과 + gradient check 통과 + MNIST baseline 1회 실행 기록 + REPORT 작성

> 질문: 이 과제가 정확도를 목표로 삼지 않는 이유는 무엇일까요? (README "완료 기준" 참고)

---

## Level 1. 학습 루프 `train()` : 네 단계

[src/training.py:39](src/training.py:39) 에서 반복문, 미니배치, epoch 평균은 이미 작성되어 있습니다.
비어 있는 것은 미니배치 하나에서 실행할 네 단계의 연결뿐입니다.

| 단계 | 부르는 것 | 넣는 것 | 돌려받는 것 / 일어나는 일 |
|---|---|---|---|
| ① Forward | `model.forward(x, train=True)` | `x_batch` (B, 784) | logits (B, 10). 각 층이 backward용 값(x, mask)을 저장 |
| ② Loss | `criterion.forward(logits, y)` | logits, `y_batch` (B,) | loss 스칼라. 확률 `y_prob`를 저장 |
| ③ Backward | `criterion.backward()` → `model.backward(...)` | (인자 없음) → dlogits (B, 10) | `model.grads`가 W1, b1, W2, b2의 gradient로 채워짐 |
| ④ Update | `optimizer.update(params, grads)` | `model.params`, `model.grads` | params 배열이 **제자리에서** 바뀜 |

### 순서가 이래야 하는 이유
- Backward는 Forward 때 저장한 x, mask, y_prob가 있어야 계산할 수 있습니다.
- Backward의 출발점은 loss이므로 Loss가 먼저 계산되어 있어야 합니다.
- Update는 Backward가 채운 grads로 합니다. 순서를 바꾸면 이전 배치의 gradient로 갱신하게 됩니다.

### 제공 코드가 대신 해 주는 것
- `iterate_minibatches`: 데이터를 섞고 batch_size씩 잘라 줍니다. 마지막 배치는 더 작을 수 있습니다.
- MNIST 60,000장, batch 128이면 epoch당 469번 갱신하고 마지막 배치는 96장입니다.
- epoch마다 배치 loss의 평균을 기록해 `loss_history`로 돌려줍니다.

### 탐색 실습 (지금 바로 실행 가능)

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from training import iterate_minibatches

x = np.random.rand(1000, 784); y = np.random.randint(0, 10, 1000)
shapes = [xb.shape for xb, yb in iterate_minibatches(x, y, 128)]
print(len(shapes), shapes[0], shapes[-1])
# 8 (128, 784) (104, 784)
```

> 질문: 1000장을 128씩 자르면 왜 8번이고 마지막은 104장일까요?

### TODO 위치
- [src/training.py:60](src/training.py:60)의 `raise NotImplementedError(...)` 줄은 구현을 시작할 때 지웁니다.
- [src/training.py:70](src/training.py:70)~81의 TODO 1~4. 주석에 부를 함수가 모두 적혀 있습니다.
- ③은 호출이 두 개입니다. 한 호출의 반환값을 다른 호출에 넘기는 연결입니다.

---

## Level 2. 모델 `TwoLayerNet` (전부 제공) : 부품을 엮는 방법

[src/network.py](src/network.py)는 구현하지 않지만, 레이어 TODO가 어떤 규칙을 지켜야 하는지 여기서 정해집니다.

### 구조

| 이름 | shape | 의미 |
|---|---|---|
| W1 | (784, 128) | 첫 Affine 가중치 |
| b1 | (128,) | 첫 Affine 편향 |
| W2 | (128, 10) | 두 번째 Affine 가중치 |
| b2 | (10,) | 두 번째 Affine 편향 |

`layers = [Affine, ReLU, Affine]`이고 파라미터는 총 101,770개입니다.

### 이 파일에서 읽어 낼 규칙 세 가지
1. **forward는 순서대로, backward는 역순으로** ([network.py:94](src/network.py:94), [network.py:110](src/network.py:110))
   - 각 `layer.forward(입력)`은 다음 층의 입력을 돌려줍니다.
   - 각 `layer.backward(dout)`은 **그 층 입력에 대한 gradient**를 돌려줍니다. 그것이 바로 앞 층의 dout이 됩니다.
   - 그래서 모든 레이어의 backward 반환값 shape은 그 층 forward 입력 shape과 같아야 합니다.
2. **레이어와 params는 같은 배열을 공유합니다** ([network.py:61](src/network.py:61))
   - `model.affine1.W is model.params["W1"]` → `True`
   - optimizer가 params를 제자리에서 바꾸면 레이어도 바뀐 값을 봅니다. 새 배열을 대입하면 연결이 끊깁니다. Day 3 SGD의 핵심 주의점입니다.
3. **모델의 마지막 출력은 logits입니다.** 확률과 loss는 `SoftmaxWithLoss`가 담당합니다.
   - 예측만 할 때는 softmax 없이 logits에 argmax를 써도 같습니다. softmax가 순서를 바꾸지 않기 때문입니다.

### 초기화(He, 제공)
W는 표준정규분포 × √(2/입력 수)로 만듭니다. W1의 실제 표준편차 0.0505 = √(2/784)입니다.
값이 작고 고르게 퍼져 있어서 학습 전 logits가 서로 비슷하고, 그래서 초기 loss가 ln(10) ≈ 2.3 근처가 됩니다.

### 탐색 실습

```python
from network import TwoLayerNet
m = TwoLayerNet()
for k, v in m.params.items(): print(k, v.shape)
print([type(l).__name__ for l in m.layers])          # ['Affine', 'ReLU', 'Affine']
print(m.affine1.W is m.params["W1"])                 # True
print(sum(v.size for v in m.params.values()))        # 101770

m.forward(x[:4])   # NotImplementedError: Affine.forward를 구현하세요.
```

마지막 줄은 위에서 내려오다가 **처음 만나는 빈 부품**이 어디인지 보여 줍니다. top-down으로 보면 Day 1의 첫 TODO가 `Affine.forward`인 이유가 여기 있습니다.

---

## Level 3. 부품의 계약(interface)

구현 전에 각 부품이 **무엇을 받고, 무엇을 돌려주고, 무엇을 저장해야 하는지**부터 정리합니다. 테스트는 이 계약을 그대로 검사합니다.

| 부품 | forward: 입력 → 출력 | forward에서 저장 | backward: 입력 → 출력 | backward 부수효과 |
|---|---|---|---|---|
| `Affine` | x (B, in) → (B, out) | `self.x` | dout (B, out) → dx (B, in) | `self.dW` (in, out), `self.db` (out,) |
| `ReLU` | x (임의) → 같은 shape | `self.mask` (x <= 0 위치) | dout → 같은 shape | 없음 |
| `SoftmaxWithLoss` | logits (B, C), y (B,) 정수 → 스칼라 | `self.y_prob` (B, C), `self.y_true` | (인자 없음) → dlogits (B, C) | 없음 |
| `SGD.update` | params, grads | 없음 | 없음 | params를 제자리 갱신 |

공통 규칙:
- **입력 배열이나 저장한 배열을 직접 고치지 않습니다.** 고쳐야 하면 복사본을 고칩니다. (ReLU forward, Softmax backward 테스트가 검사)
- **gradient의 shape은 그 대상의 shape과 같습니다.** dW는 W와, db는 b와, dx는 x와 같습니다.

### 3-1. Affine (Day 1 forward / Day 2 backward)

forward: `y = x·W + b`
- (B, in)·(in, out) → (B, out). b (out,)는 브로드캐스팅으로 모든 행에 더해집니다.
- 테스트 손계산: x = [[1,2],[3,4]], W = [[1,2,3],[4,5,6]], b = [1,0,-1] → [[10,12,14],[20,26,32]]

backward (과제 문서 7장의 식): 원소 하나로 쓰면 `y_ik = Σ_j x_ij · W_jk + b_k`

| 구할 것 | 원소 단위 식 | 행렬로 쓰면 | shape 확인 |
|---|---|---|---|
| dW | ∂L/∂W_jk = Σ_i x_ij · dout_ik | xᵀ · dout | (in, B)·(B, out) = (in, out) ✓ |
| db | ∂L/∂b_k = Σ_i dout_ik | dout을 배치 축(axis 0)으로 합 | (out,) ✓ |
| dx | ∂L/∂x_ij = Σ_k dout_ik · W_jk | dout · Wᵀ | (B, out)·(out, in) = (B, in) ✓ |

- 직관: W_jk는 모든 샘플 i에서 x_ij와 곱해졌으므로, 모든 샘플의 기여를 더합니다. b_k는 모든 샘플에 똑같이 더해졌으므로 dout을 배치 방향으로 더합니다.
- shape만 맞추려 해도 곱셈 순서가 하나로 정해집니다. 외우기보다 shape으로 확인하세요.
- 테스트 손계산 (dout = [[1,0,-1],[2,1,0]]):
  - dW = [[7,3,-1],[10,4,-2]]
  - db = [3,1,-1]
  - dx = [[-2,-2],[4,13]]
  직접 손으로 계산해서 이 값이 나오는지 확인해 보세요.
- forward에서 `self.x`를 저장해야 하는 이유가 dW 식에 있습니다.

### 3-2. ReLU (Day 1 forward / Day 2 backward)

forward: `max(0, x)`. x <= 0 위치를 mask로 기억합니다. x가 정확히 0이어도 막힙니다.

backward: ReLU의 기울기는 x > 0이면 1, 아니면 0입니다. 따라서 forward 때 막혔던 위치는 gradient도 0이고, 나머지는 dout이 그대로 통과합니다.
- 테스트 손계산: x = [[-1,2],[0,-3]], dout = [[5,7],[9,11]] → [[0,7],[0,0]]
- mask를 forward에서 저장해 두는 이유: backward 때는 x가 없고 dout만 들어옵니다.

### 3-3. SoftmaxWithLoss (Day 1 forward / Day 2 backward)

forward (이전 Day 1 설명 요약):
1. 행마다 최댓값을 뺍니다(max-shift). 결과는 같고 오버플로가 사라집니다.
2. exp → 행 합으로 나눔 → 확률. 각 행의 합이 1입니다.
3. 확률과 정답을 저장합니다.
4. 정답 클래스 확률만 골라 −ln 하고 배치 평균을 냅니다. log(0)을 피하려고 `np.clip`으로 하한 1e-7을 둡니다.
- 테스트 검증값: 모든 logits가 같으면 ln(10) = 2.302585. logits [1000, 1001, 1002], 정답 2 → 0.40760596

backward: `dlogits = (확률 − 정답 one-hot) / B`

왜 이렇게 단순해지는가 (샘플 하나, 정답 t):

```text
L = −ln p_t = −z_t + ln Σ_j e^(z_j)

∂L/∂z_k = −[k == t] + e^(z_k) / Σ_j e^(z_j)
        = p_k − onehot_k
```

배치 평균을 냈으므로 마지막에 B로 나눕니다.
- 테스트 손계산: logits = 0 (2×3), 정답 [0, 1] → 확률은 모두 1/3
  → [[1/3−1, 1/3, 1/3], [1/3, 1/3−1, 1/3]] / 2
- 성질: 각 행의 합이 0입니다. 확률의 합도 1, one-hot의 합도 1이기 때문입니다.
- clip을 써야 하는 이유: 위 미분은 −ln p를 그대로 미분한 결과입니다. ln(p + 1e-7)을 쓰면 다른 함수를 미분하게 되어 gradient check에서 미세하게 어긋납니다.
- `self.y_prob`를 직접 고치지 말고 복사본에서 정답 위치를 바꿉니다.

### 3-4. gradient check (제공) : backward가 맞는지 확인하는 방법

[src/training.py:94](src/training.py:94). 파라미터 하나를 ±eps만큼 움직여 loss 변화를 직접 재고(수치 미분), backward 결과(해석적 미분)와 비교합니다.

```text
numeric = (loss(w + eps) − loss(w − eps)) / (2·eps)
```

```python
f = lambda w: (w - 3) ** 2
w, eps = 5.0, 1e-5
print((f(w + eps) - f(w - eps)) / (2 * eps), 2 * (w - 3))   # 3.99999999984... 4.0
```

- 허용 상대 오차는 1e-6입니다.
- W2/b2에서 실패하면 Softmax backward나 두 번째 Affine을, W1/b1에서만 실패하면 ReLU나 첫 번째 Affine을 먼저 의심합니다. backward가 역순으로 흐르기 때문입니다.

### 3-5. SGD (Day 3)

`param ← param − lr · grad`
- gradient는 loss가 **가장 빠르게 커지는 방향**입니다. 그래서 반대로 lr만큼 갑니다.
- 반드시 **제자리 갱신**이어야 합니다. Level 2의 배열 공유 때문입니다.

```python
a = np.zeros(3); d = {"W": a}
d["W"] -= 1;           print(a, d["W"] is a)   # [-1. -1. -1.] True   ← a도 바뀜
d["W"] = d["W"] - 1;   print(a, d["W"] is a)   # [-1. -1. -1.] False  ← a는 그대로, 연결 끊김
```

제공된 `Adam.update`([src/optimizers.py:67](src/optimizers.py:67))가 마지막 줄에서 params를 어떻게 갱신하는지 읽어 보면 참고가 됩니다.

---

## Level 4. NumPy 도구 상자

TODO에서 쓰게 될 도구들입니다. 조합은 직접 하세요.

| 도구 | 하는 일 | 작은 예 |
|---|---|---|
| `a @ b` | 행렬 곱 | (2,3) @ (3,4) → (2,4) |
| 브로드캐스팅 | shape이 다른 배열끼리 연산 | (5,3) + (3,) → 각 행에 더함 |
| `axis=0` / `axis=1` | 어느 축을 따라 줄일지 | (B,C)에서 axis=0 → (C,), axis=1 → (B,) |
| `keepdims=True` | 줄인 축을 1로 남김 | (B,C) → (B,1). (B,C)와 바로 연산 가능 |
| `np.max`, `np.sum`, `np.mean` | 최댓값, 합, 평균 | `np.sum(a, axis=0)` |
| `np.exp`, `np.log` | 지수, 자연로그 | `np.log(np.e)` → 1.0 |
| `np.clip(a, lo, hi)` | 범위 밖 값을 잘라냄 | `np.clip([0, 0.5], 1e-7, 1)` → [1e-7, 0.5] |
| `a[np.arange(n), idx]` | 행마다 다른 열 하나씩 고르기 | 행 0의 idx[0]열, 행 1의 idx[1]열 … |
| `a[mask] = 0` | bool 배열이 True인 위치만 바꾸기 | `a = np.array([1,-2]); a[a < 0] = 0` |
| `a.copy()` | 독립된 복사본 | 원본을 지키며 수정할 때 |
| `a.T` | 전치 | (3,2) → (2,3) |
| `a -= b` | 제자리 연산 | 같은 배열 객체를 유지 |

---

## 구현 순서와 체크리스트

이해는 위에서 아래로 했지만, **구현은 아래 부품부터 Day 순서로** 합니다. 테스트가 Day별로 나뉘어 있고 팀이 매일 리뷰하기 때문입니다.

**Day 1**
- [ ] `Affine.forward` → `.venv\Scripts\python.exe -m pytest tests/test_affine.py -v -k Forward`
- [ ] `ReLU.forward` → `... tests/test_relu.py -v -k Forward`
- [ ] `SoftmaxWithLoss.forward` → `... tests/test_softmax_with_loss.py -v -k Forward`
- [ ] `.venv\Scripts\python.exe tools/selfcheck.py --day 1`

**Day 2**
- [ ] `SoftmaxWithLoss.backward` → `... tests/test_softmax_with_loss.py -v -k Backward`
- [ ] `ReLU.backward` → `... tests/test_relu.py -v -k Backward`
- [ ] `Affine.backward` → `... tests/test_affine.py -v -k Backward`
- [ ] gradient check → `... tests/test_gradient_check.py -v -s`
- [ ] `.venv\Scripts\python.exe tools/selfcheck.py --day 2`

**Day 3**
- [ ] `SGD.update` → `... tests/test_sgd.py -v`
- [ ] `train()` 네 단계 → `... tests/test_training_smoke.py -v`
- [ ] 전체 → `.venv\Scripts\python.exe -m pytest tests/ -v`
- [ ] `.venv\Scripts\python.exe tools/selfcheck.py --day 3`, `--all`
- [ ] MNIST baseline 1회: `mnist_lab.ipynb` cell 26. 처음 실행할 때 `data/mnist.npz`(약 11MB)를 내려받습니다.
- [ ] `REPORT.md`, `LEARNING_LOG.md` 작성

막히면 테스트 실패 메시지와 내가 쓴 코드를 함께 보여 주세요. 정답을 대신 쓰지 않고 어디가 왜 틀렸는지 짚어 드립니다.

---

## 코드 없이 답할 질문

selfcheck에 나오는 질문에 위 내용을 묶은 질문을 더했습니다. `LEARNING_LOG.md`에 답을 적어 보세요.

**Day 1**
1. Affine.forward가 입력 x를 저장해야 하는 이유는?
2. logits와 확률은 어떻게 다른가?
3. 모든 logits가 같을 때 loss가 ln(10)인 이유는?
4. b의 shape이 (B, 128)이 아니라 (128,)인 이유는?

**Day 2**
1. dW, db, dx의 shape은 각각 무엇과 같아야 하는가?
2. ReLU backward에서 gradient가 0이 되는 위치는?
3. gradient check는 어떤 두 gradient를 비교하는가?
4. Softmax+CE의 gradient가 (확률 − one-hot)/B 가 되는 과정을 설명할 수 있는가?
5. backward가 역순으로 흐르는 이유는? W1의 gradient를 구하려면 무엇이 먼저 필요한가?

**Day 3**
1. SGD가 파라미터 배열을 제자리에서 갱신해야 하는 이유는?
2. Forward, Loss, Backward, Update가 이 순서인 이유는?
3. loss 감소가 일반화 성능까지 보장하지 않는 이유는?
4. gradient의 반대 방향으로 가면 loss가 줄어드는 이유는?
