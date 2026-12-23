# Optimization and Regularization on Fashion-MNIST

**한국어** · [English](README.en.md)

## Overview

딥러닝을 공부하면서 배운 Optimization과 Regularization 기법을 직접 구현해 보고, 기법별로 학습 과정과 이미지 분류 성능을 비교하고 싶었다.

Fashion-MNIST의 의류 이미지를 10개 클래스로 분류하는 MLP를 만들었다. 먼저 모델 구조를 고정하고 Optimizer를 바꿔 가며 학습했다. 이후에는 Optimizer를 Adam으로 고정하고, 기본 모델에 L2 Regularization, Dropout, Batch Normalization을 하나씩 적용해 검증 데이터에서의 성능을 비교했다.

이 과정에서 Optimizer에 따라 적절한 학습률이 달라지는 이유를 이해했다. 기본 MLP와 Dropout 모델을 비교하면서 학습을 언제 멈추느냐에 따라 최종 모델 선택이 달라질 수 있다는 점도 배웠다.

## 1. Baseline

28 × 28 이미지를 길이 784인 벡터로 펼친 뒤, 뉴런이 각각 256개, 128개인 두 은닉층에 차례로 통과시켰다. 각 은닉층에는 ReLU를 적용했고 손실 함수로는 Cross-Entropy를 사용했다.

학습용 이미지 60,000장을 Train Set 50,000장과 Dev Set 10,000장으로 나눴다. 별도의 Test Set 10,000장은 최종 모델을 평가할 때만 사용했다.

먼저 [이미지 100장으로 학습 코드를 점검](notebooks/00_sanity_check.ipynb)한 뒤 [Full-batch Gradient Descent](notebooks/01_baseline.ipynb)를 구현했다. 전체 학습 데이터를 한 번에 사용하면 한 epoch에 한 번, batch size를 128로 줄이면 한 epoch에 391번 파라미터를 업데이트했다.

## 2. Optimization

[Optimizer 비교 실습](notebooks/02_optimization.ipynb)에서는 PyTorch의 `loss.backward()`로 기울기를 계산하고, Mini-batch GD, Momentum, RMSProp, Adam의 파라미터 업데이트 식을 직접 구현했다.

RMSProp은 학습률을 0.1로 설정했을 때 한 epoch 후 학습 정확도가 9.95%였다. 같은 seed로 모델을 다시 초기화하고 학습률을 0.001로 낮추자 81.59%까지 올랐다. RMSProp은 기울기 제곱의 이동평균을 이용해 업데이트 크기를 조절하므로, Mini-batch GD와 같은 학습률을 써도 실제로 파라미터가 변하는 폭은 달랐다.

네 Optimizer 모두 batch size를 128로 두고 10 epochs 동안 학습했다. 마지막 epoch에서 Dev Loss가 가장 낮았던 Optimizer는 Adam이었다.

| Optimizer | Learning rate | Dev loss | Dev accuracy |
| --- | ---: | ---: | ---: |
| Mini-batch GD | 0.1 | 0.3668 | 86.68% |
| Momentum | 0.1 | 0.3448 | 87.32% |
| RMSProp | 0.001 | 0.3375 | 88.18% |
| Adam | 0.001 | 0.3001 | 89.02% |

![Optimizer별 Dev Loss 변화](results/optimizer_dev_loss.png)

## 3. Regularization and Generalization

[Regularization 실습](notebooks/03_regularization.ipynb)에서는 각 층의 가중치로 L2 Penalty를 계산해 손실 함수에 더했다. Dropout과 Batch Normalization은 PyTorch 모듈을 사용해 각각 별도의 모델에 적용했다.

Batch Normalization의 동작을 확인하기 위해 배치에서 첫 번째 이미지는 그대로 두고 나머지 31장만 바꿔 보았다. 학습할 때는 배치의 평균과 분산이 바뀌어 첫 번째 이미지의 출력도 달라졌다. 평가할 때는 학습 중 누적한 평균과 분산을 사용해 출력이 같았다.

10 epochs를 학습한 시점에는 기본 MLP의 Dev Loss가 0.3001로 Dropout 모델의 0.3168보다 낮았다. [최종 비교](notebooks/04_final_evaluation.ipynb)에서는 Adam의 학습률을 0.001, batch size를 128로 고정하고 각 모델을 최대 50 epochs까지 학습했다. Dev Loss가 5 epochs 연속으로 개선되지 않으면 학습을 멈추고 최저 Dev Loss를 기록한 모델을 복원하도록 Early Stopping을 구현했다.

아래 표는 각 모델의 Dev Loss가 가장 낮았던 시점의 결과다. Epoch 번호는 노트북과 같이 0부터 센다.

| Model | Best epoch | Dev loss | Dev accuracy |
| --- | ---: | ---: | ---: |
| Baseline | 9 | 0.3001 | 89.02% |
| L2 (λ = 0.0001) | 11 | 0.3048 | 88.62% |
| Dropout (p = 0.2) | 21 | 0.2954 | 89.43% |
| Batch Normalization | 9 | 0.3187 | 89.13% |

![Early Stopping을 적용한 네 모델의 Dev Loss 변화](results/final_dev_loss_comparison.png)

Dev Loss가 0.2954로 가장 낮았던 epoch 21의 Dropout 모델을 선택했다. 이 모델의 **Test Accuracy는 89.04%, Test Loss는 0.3204**였다.

기본 MLP와 Dropout 모델의 최저 Dev Loss 차이는 0.0047이었다. 두 모델 모두 seed를 42로 고정해 한 번씩 학습했기 때문에, 다른 초기값에서도 같은 결과가 나올지는 확인하지 못했다.

## Run

저장소 최상위 폴더에서 아래 명령을 실행한 뒤 [노트북](notebooks/)을 열어 셀을 순서대로 실행한다. 최종 비교만 재현하려면 04번 노트북부터 실행하면 된다.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Fashion-MNIST는 처음 실행할 때 `data/`에 다운로드된다. [공통 코드](src/)와 [Optimizer별 학습 기록](results/optimizer_history.csv), [모델별 학습 기록](results/model_history.csv)을 함께 정리했다. 02번과 04번 노트북을 다시 실행하면 해당 CSV와 그래프가 갱신된다.
