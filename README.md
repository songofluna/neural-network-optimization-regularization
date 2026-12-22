# Optimization and Regularization on Fashion-MNIST

**한국어** · [English](README.en.md)

## 1. Motivation

딥러닝에서 Optimization, Regularization, Generalization을 공부하고 나서, 배운 기법들을 하나씩 직접 구현해 보았다. Fashion-MNIST의 옷 이미지를 분류하는 간단한 MLP를 만들고, 우선 Gradient Descent부터 시작했다.

실습 도중에 이런 결과가 나왔다. 구조가 같은 두 모델에 같은 데이터를 넣고 한 epoch씩 학습했는데, Mini-batch Gradient Descent의 training accuracy는 80.45%, RMSProp은 9.95%였다. Fashion-MNIST의 class가 10개이니 RMSProp을 쓴 쪽은 무작위로 찍는 수준이었다.

두 경우 모두 learning rate는 0.1이었다. 그런데 **서로 다른 optimizer에 같은 learning rate를 넣으면 실제로 parameter가 움직이는 크기도 비슷할까?**

## 2. Full-batch vs. Mini-batch

28 × 28 이미지를 길이 784인 벡터로 펴고, 256개와 128개의 unit을 갖는 두 hidden layer에 차례로 통과시켰다. 각 hidden layer에는 ReLU를 적용하고 마지막에는 10개의 logit을 출력하도록 했다. Loss는 Cross-Entropy를 사용했다.

Fashion-MNIST의 training set 60,000장 중 50,000장은 학습에, 10,000장은 모델 선택에 사용했다. 이 글에서는 뒤의 10,000장을 dev set이라고 부른다. 별도로 제공되는 test set 10,000장은 마지막에 사용했다.

처음에는 [이미지 100장만 골라](notebooks/00_sanity_check.ipynb) 같은 데이터로 계속 학습시켰다. 작은 데이터조차 외우지 못한다면 optimizer를 바꾸기 전에 학습 코드를 먼저 살펴볼 필요가 있기 때문이다. Epoch 300에서 100장을 모두 맞히는 것을 확인하고 전체 training set으로 넘어갔다.

[Full-batch Gradient Descent](notebooks/01_baseline.ipynb)에서는 50,000장의 loss를 평균 내고, 이 값에 대해 gradient를 구한 뒤 parameter를 한 번 업데이트했다. 100 epochs를 학습시켜도 업데이트는 100번이다.

반면 batch size를 128로 줄이면 50,000장을 한 번 보는 동안 128장씩 390번, 남은 80장으로 한 번 더 업데이트한다. 한 epoch에만 391번 업데이트하는 셈이다. 실제로 Mini-batch GD의 첫 epoch에서 dev accuracy는 79.79%였다. Full-batch GD에서 마지막으로 출력한 epoch 90의 값은 64.12%였다.

여기서 epoch 수만 비교하면 한 가지를 놓치게 된다. Mini-batch GD는 데이터를 한 번 봤을 때 이미 Full-batch GD의 100 epochs보다 더 많이 parameter를 수정한 상태였다.

## 3. Momentum, RMSProp and Adam

[Optimizer 비교 실습](notebooks/02_optimization.ipynb)에서는 PyTorch의 `loss.backward()`로 gradient를 구하고, 그 뒤의 업데이트는 직접 작성했다. Mini-batch GD에서는 현재 gradient를 그대로 사용했다. Momentum에서는 이전까지의 gradient를 지수이동평균으로 누적해 두고 그 방향으로 이동했다.

그렇다면 RMSProp에서는 왜 같은 learning rate로 학습이 잘 되지 않았을까?

RMSProp은 각 parameter에 대해 **gradient의 제곱**을 누적한다. 하나의 parameter만 떼어 놓고, 현재 gradient를 $`g_t`$라고 하자. 실습에서 사용한 식은 다음과 같다.

```math
s_t = 0.9s_{t-1} + 0.1g_t^2, \qquad
\Delta\theta_t = -\eta\frac{g_t}{\sqrt{s_t}+10^{-8}}.
```

처음에는 $`s_0=0`$이다. 첫 업데이트에서 아주 작은 상수항을 무시하면 분모가 $`\sqrt{0.1}|g_1|`$가 되므로, 분자와 분모에서 gradient의 크기가 약분된다.

예를 들어 gradient가 0.01이고 learning rate가 0.1이라면, Mini-batch GD에서 이 parameter는 0.001만큼 움직인다. 같은 조건에서 RMSProp의 첫 이동량은 약 **0.316**이다. Learning rate를 똑같이 두었는데도 첫걸음의 크기가 300배 넘게 차이 난다.

같은 seed로 모델을 다시 초기화하고 RMSProp의 learning rate를 0.001로 낮춰 보았다. 한 epoch 후 training accuracy는 9.95%에서 81.59%로 올라갔다.

Adam에서는 gradient와 그 제곱의 이동평균을 모두 저장했다. 두 값을 0에서 시작하므로 초반의 편향을 보정할 때는 지금까지 몇 번 업데이트했는지도 알아야 한다. 그래서 코드에서 `step`은 mini-batch마다 1씩 증가하고, 다음 epoch가 시작되어도 이어서 센다.

```python
with torch.no_grad():
    m.mul_(beta1).add_((1 - beta1) * grad)
    v.mul_(beta2).add_((1 - beta2) * grad.pow(2))

    m_hat = m / (1 - beta1 ** step)
    v_hat = v / (1 - beta2 ** step)
    parameter -= learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)
```

네 방법 모두 batch size를 128로 두고 10 epochs 동안 학습했다. 아래 표는 3,910번의 업데이트를 마친 시점의 결과이다. 그래프와 노트북에서 epoch 번호는 0부터 시작한다.

| Optimizer | Learning rate | Train accuracy | Dev accuracy | Dev loss |
|---|---:|---:|---:|---:|
| Mini-batch GD | 0.1 | 88.00% | 86.68% | 0.3668 |
| Momentum | 0.1 | 89.17% | 87.32% | 0.3448 |
| RMSProp | 0.001 | 91.09% | 88.18% | 0.3375 |
| Adam | 0.001 | 91.70% | 89.02% | 0.3001 |

![네 optimizer의 epoch별 dev loss](results/optimizer_dev_loss.png)

이번 설정에서는 Adam의 dev loss가 가장 낮았다. 이후 실습에서는 Adam을 그대로 사용하고, 모델이 training set에 얼마나 잘 맞는지와 처음 보는 이미지에서 얼마나 잘 맞히는지를 함께 살펴보았다.

## 4. Regularization and Generalization

[Regularization 실습](notebooks/03_regularization.ipynb)에서 먼저 해 본 것은 loss에 L2 penalty를 더하는 것이었다. 각 layer의 weight를 제곱해서 더한 뒤 $`\lambda/2`$를 곱했고, bias는 제외했다. $`\lambda=10^{-4}`$로 두고 10 epochs를 학습했다.

Train accuracy와 dev accuracy의 차이는 2.68%p에서 2.33%p로 줄었다. 그런데 dev accuracy는 89.02%에서 88.87%로 오히려 조금 떨어졌다. 직접 수치를 보면 train accuracy가 91.70%에서 91.20%로 더 많이 떨어지면서 둘 사이의 간격이 좁아진 것이다. **두 정확도의 차이가 줄었다는 사실만으로 새로운 데이터에서 더 잘 맞힌다고 볼 수 있을까?** 이 경우에는 그렇지 않았다.

Dropout과 Batch Normalization은 학습할 때와 평가할 때 동작이 다르다. 같은 이미지를 넣었을 때 출력이 어떻게 바뀌는지 확인해 보았다.

- **Dropout**은 두 hidden layer의 ReLU 뒤에 각각 적용했다. 같은 입력을 두 번 넣으면 `train()`에서는 매번 다른 activation이 빠져 출력이 달라졌다. `eval()`에서는 두 출력이 같았다.
- **Batch Normalization**은 두 hidden layer의 Linear와 ReLU 사이에 넣었다. 한 장은 그대로 두고 같은 batch에 들어가는 나머지 31장만 바꿨다. `train()`에서는 첫 번째 이미지의 출력까지 달라졌다. `eval()`에서는 학습 중에 누적한 평균과 분산을 사용하므로 두 출력이 같았다.

두 실험 모두 `torch.no_grad()` 안에서 실행했다. Gradient 계산을 꺼 둔 상태에서도 모델이 training mode이면 Dropout과 BatchNorm은 학습할 때와 같이 동작했다.

## 5. Early Stopping and Model Selection

앞에서와 같이 10 epochs까지만 학습하면 기본 MLP의 dev loss는 0.3001, Dropout을 적용한 모델은 0.3168이었다. 여기서 실험을 끝냈다면 기본 MLP를 선택했을 것이다.

그런데 Dropout 모델을 50 epochs까지 학습시켜 보니 dev loss가 가장 낮았던 시점은 epoch 21이었다. 그렇다면 다른 모델도 각자 dev loss가 가장 낮았던 시점에서 비교하면 어떨까?

[최종 비교](notebooks/04_final_evaluation.ipynb)에서는 네 모델을 각각 처음부터 다시 학습했다. Adam의 learning rate는 0.001, batch size는 128, seed는 42로 고정했다. 최대 50 epochs까지 학습하되, dev loss가 5 epochs 연속으로 최솟값을 갱신하지 못하면 학습을 멈추고 가장 낮았던 시점의 모델을 복원했다.

![모델별 학습 종료 시점까지의 dev loss](results/final_dev_loss_comparison.png)

| Model | 선택한 epoch | 중단한 epoch | Dev loss | Dev accuracy |
|---|---:|---:|---:|---:|
| Baseline | 9 | 14 | 0.3001 | 89.02% |
| L2 (λ = 0.0001) | 11 | 16 | 0.3048 | 88.62% |
| Dropout (p = 0.2) | 21 | 26 | **0.2954** | **89.43%** |
| BatchNorm | 9 | 14 | 0.3187 | 89.13% |

한 가지 더 눈에 띄는 점이 있다. Dropout 모델이 학습을 멈춘 epoch 26의 dev accuracy는 89.78%였다. 복원한 epoch 21보다 10,000장 중 35장을 더 맞혔다. 그런데 dev loss는 0.2954에서 0.3070으로 커졌다.

가령 정답이 운동화인 이미지를 모델이 두 번 모두 부츠로 분류했다고 하자. 정답인 운동화에 부여한 확률이 0.3에서 0.01로 떨어져도 accuracy에서는 똑같이 한 장을 틀린 것이다. 반면 Cross-Entropy는 이 한 장에 대해 약 1.20에서 4.61로 커진다. 이렇게 정답에 부여한 확률까지 고려하면 맞힌 개수가 늘어도 평균 loss는 커질 수 있다.

처음 정한 기준에 따라 epoch 21의 Dropout 모델을 선택했다. 이 모델로 test set을 한 번만 평가한 결과, **test accuracy는 89.04%, test loss는 0.3204**였다.

기본 MLP와 Dropout의 최저 dev loss 차이는 0.0047이었다. Seed 하나로 얻은 작은 차이인 만큼, 여기서 확인한 것은 학습을 언제까지 진행하고 어떤 기준으로 모델을 고르느냐에 따라 같은 실습에서도 선택이 달라질 수 있다는 점이다.

## 6. Notebooks

| Notebook | 실습 내용 |
|---|---|
| [00 · Sanity Check](notebooks/00_sanity_check.ipynb) | 이미지 100장으로 학습 과정 점검 |
| [01 · Baseline](notebooks/01_baseline.ipynb) | Full-batch Gradient Descent |
| [02 · Optimization](notebooks/02_optimization.ipynb) | 네 가지 업데이트 방식 구현과 [epoch별 결과](results/optimizer_history.csv) |
| [03 · Regularization](notebooks/03_regularization.ipynb) | L2, Dropout, Early Stopping, Batch Normalization |
| [04 · Final Evaluation](notebooks/04_final_evaluation.ipynb) | [모델별 학습 기록](results/model_history.csv), checkpoint 선택과 test 평가 |

저장소를 내려받은 뒤 최상위 폴더에서 실행한다.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

각 노트북은 독립적으로 실행할 수 있다. 최종 비교만 다시 해 보려면 04를 열어 위에서부터 실행하면 된다. Fashion-MNIST는 첫 실행 시 `data/`에 다운로드된다. 공통 코드는 [src/](src/)에 모았다. 02와 04를 다시 실행하면 [results/](results/)의 해당 CSV와 그래프가 새 결과로 갱신된다. 위의 수치는 노트북에 저장된 원래 실행 기록이며, 실행 환경에 따라 조금씩 달라질 수 있다.
