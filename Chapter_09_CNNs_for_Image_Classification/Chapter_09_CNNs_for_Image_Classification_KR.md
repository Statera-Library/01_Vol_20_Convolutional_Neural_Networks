**Volume 20. Convolutional Neural Networks**

# 09. CNNs for Image Classification

## 09.00 Classification Pipeline Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

이미지 분류(Image Classification)는 컴퓨터 비전(Computer Vision)의 기본적인 작업 중 하나로, 인공지능 모델(Artificial Intelligence Model)이 입력 이미지의 시각적 특성에 따라 의미론적 범주(Semantic Category)를 할당하는 작업이다. 합성곱 신경망(Convolutional Neural Networks, CNNs)은 이미지 데이터로부터 계층적 공간 표현(Hierarchical Spatial Representation)을 직접 학습할 수 있으므로, 수작업으로 설계된 특징(Handcrafted Feature)에 대한 의존성을 줄이며 이러한 작업에 효과적인 아키텍처 기반(Architectural Foundation)을 제공한다.

분류 파이프라인(Classification Pipeline)은 원시 이미지(Raw Image)를 의미 있는 범주형 예측(Categorical Prediction)으로 변환하는 전체 계산 작업 흐름(Computational Workflow)을 의미한다. 여기에는 문제 정의(Problem Definition), 데이터셋 준비(Dataset Preparation), 이미지 전처리(Image Preprocessing), 데이터 증강(Data Augmentation), 모델 구축(Model Construction), 학습(Training), 검증(Validation), 평가(Evaluation), 추론(Inference)이 포함된다. 각각의 구성 요소는 분류 시스템의 전반적인 신뢰성(Reliability), 정확도(Accuracy), 계산 효율성(Computational Efficiency), 일반화 능력(Generalization Capability)에 기여한다.

이미지 분류 파이프라인의 개발은 대상 문제(Target Problem)를 명확하게 정의하는 것에서 시작된다. 모델을 개발하기 전에 범주의 수, 클래스 간 관계(Class Relationship), 예상 입력 특성(Input Characteristics), 운영 요구사항(Operational Requirements)을 설정해야 한다. 자연 환경의 객체를 인식하도록 설계된 분류 시스템은 제조 결함(Manufacturing Defect)이나 의료 이상(Medical Abnormality)을 식별하는 시스템과 서로 다른 아키텍처 구성(Architectural Configuration) 및 학습 전략(Learning Strategy)을 요구할 수 있다.

데이터셋 준비(Dataset Preparation)는 지도학습 기반 이미지 분류(Supervised Image Classification)의 기반을 제공한다. 각각의 학습 이미지는 의미론적 내용(Semantic Content)을 나타내는 적절한 클래스 레이블(Class Label)과 연결되어야 한다. 데이터셋에는 조명(Illumination), 방향(Orientation), 배경(Background), 크기(Scale), 질감(Texture), 객체 외관(Object Appearance)에 대한 충분한 다양성이 포함되어야 한다. 다양성이 부족하면 CNN은 이전에 관찰하지 못한 이미지에 일반화할 수 있는 표현을 학습하는 대신 데이터셋에 특화된 특성을 암기할 수 있다.

데이터셋은 일반적으로 학습(Training), 검증(Validation), 테스트(Test) 하위 집합으로 분할된다. 학습 데이터셋(Training Dataset)은 모델 매개변수(Model Parameter)를 최적화하는 데 사용되며, 검증 데이터셋(Validation Dataset)은 하이퍼파라미터 선택(Hyperparameter Selection)과 모델 체크포인트(Model Checkpoint) 결정에 활용된다. 테스트 데이터셋(Test Dataset)은 일반화 성능(Generalization Performance)에 대한 독립적인 평가를 제공한다. 이러한 하위 집합을 엄격하게 분리하는 것은 데이터 누출(Data Leakage)을 방지하고 신뢰할 수 있는 실험 결과를 확보하는 데 필수적이다.

이미지 전처리(Image Preprocessing)는 서로 다른 형식의 이미지 파일을 CNN 계산에 적합한 표준화된 수치 표현(Standardized Numerical Representation)으로 변환한다. 일반적인 전처리 연산에는 이미지 디코딩(Image Decoding), 크기 조정(Resizing), 채널 변환(Channel Conversion), 텐서 변환(Tensor Transformation), 정규화(Normalization)가 포함된다. 생성된 이미지 텐서(Image Tensor)는 선택된 아키텍처의 차원 및 수치적 요구사항을 충족해야 한다. 전처리 구성(Preprocessing Configuration)은 학습, 평가, 배포 과정에서 일관되게 유지되어야 한다.

입력 해상도(Input Resolution)는 분류 파이프라인에서 중요한 설계 변수(Design Variable)에 해당한다. 높은 해상도의 이미지는 세부적인 공간 정보(Spatial Information)를 보존하지만 계산 복잡도(Computational Complexity), 메모리 사용량(Memory Consumption), 추론 지연 시간(Inference Latency)을 증가시킨다. 낮은 해상도의 이미지는 처리 효율성(Processing Efficiency)을 향상시키지만 미세한 시각적 특성을 제거할 수 있다. 적절한 해상도는 객체 크기(Object Size), 특징 복잡도(Feature Complexity), 가용 하드웨어 자원(Hardware Resource), 요구되는 분류 정확도(Classification Accuracy)에 따라 결정된다.

데이터 증강(Data Augmentation)은 학습 샘플(Training Sample)에 제어된 변화를 도입하여 일반화 성능(Generalization Performance)을 향상시킨다. 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 회전(Rotation), 색상 조정(Color Adjustment), 기하학적 변환(Geometric Transformation)은 CNN이 다양한 시각적 조건을 경험하도록 한다. Mixup과 CutMix와 같은 고급 기법은 이미지와 레이블 사이에 추가적인 학습 관계를 생성한다. 그러나 데이터 증강은 원래 분류 대상의 의미론적 유효성(Semantic Validity)을 보존해야 한다.

CNN 아키텍처(CNN Architecture)는 연속적인 계산 계층(Computational Layer)을 통해 입력 이미지를 점차 추상화된 특징 표현(Feature Representation)으로 변환한다. 초기 합성곱 계층(Convolutional Layer)은 일반적으로 경계(Edge), 기울기(Gradient), 색상(Color), 질감(Texture)과 같은 지역적 특성을 추출한다. 중간 계층(Intermediate Layer)은 이러한 특성을 구조적 패턴(Structural Pattern)으로 결합하며, 심층 계층(Deep Layer)은 객체 구성 요소(Object Component) 및 의미론적 범주와 관련된 표현을 형성한다. 이러한 계층 구조(Hierarchy)는 효과적인 시각 인식(Visual Recognition)을 지원한다.

분류용 CNN(Classification CNN)은 일반적으로 특징 추출 백본(Feature Extraction Backbone)과 분류 헤드(Classification Head)로 구성된다. 백본(Backbone)은 합성곱 블록(Convolutional Block), 활성화 함수(Activation Function), 정규화 계층(Normalization Layer), 다운샘플링 연산(Downsampling Operation)을 통해 공간 정보를 처리한다. 분류 헤드는 추출된 표현을 클래스별 예측 점수(Class-specific Prediction Score)로 변환한다. 최종 분류 계층 이전에 공간 특징을 집계하기 위해 전역 평균 풀링(Global Average Pooling)이 자주 사용된다.

아키텍처 선택(Architecture Selection)은 분류 작업의 복잡성과 가용 계산 자원(Computational Budget)에 따라 결정된다. VGGNet과 ResNet 같은 고전적 아키텍처(Classical Architecture)는 CNN 기반 분류를 이해하기 위한 유용한 기반을 제공한다. EfficientNet, MobileNet, RegNet, ConvNeXt와 같은 현대적 아키텍처(Modern Architecture)는 표현 능력(Representation Capacity), 매개변수 효율성(Parameter Efficiency), 계산 비용(Computational Cost), 예측 성능(Predictive Performance) 사이의 균형을 확보하기 위한 다양한 접근 방식을 제공한다.

CIFAR-10은 기준 분류 파이프라인(Baseline Classification Pipeline)을 구축하고 평가하기 위한 실용적인 출발점을 제공한다. 이 데이터셋은 10개의 객체 범주로 구성된 60,000개의 컬러 이미지(Color Image)를 포함하며, 각 이미지의 공간 해상도(Spatial Resolution)는 32×32 픽셀이다. 상대적으로 작은 이미지 크기와 균형 잡힌 클래스 분포(Balanced Class Distribution)는 합성곱 아키텍처, 학습 구성(Training Configuration), 최적화 동작(Optimization Behavior), 기본적인 일반화 성능을 조사하는 데 적합하다.

CIFAR-10 CNN 기준 모델(Baseline Model)은 이후의 아키텍처 및 학습 개선 효과를 측정할 수 있는 재현 가능한 기준(Reproducible Reference)을 확립해야 한다. 합성곱 계층, 비선형 활성화 함수(Nonlinear Activation Function), 풀링 연산(Pooling Operation), 분류 헤드로 구성된 비교적 단순한 신경망이 이러한 기준을 제공할 수 있다. 학습 정확도(Training Accuracy), 검증 정확도(Validation Accuracy), 손실 곡선(Loss Curve), 매개변수 수(Parameter Count), 계산 요구사항(Computational Requirement)은 기준 모델의 성능을 종합적으로 나타낸다.

CIFAR-100은 분류 문제를 20개의 상위 클래스(Superclass)로 구성된 100개의 세부 범주(Fine-grained Category)로 확장한다. CIFAR-10과 동일한 전체 이미지 수를 포함하지만, 각각의 세부 범주에 사용할 수 있는 학습 샘플의 수는 상당히 적다. 이러한 의미론적 복잡성(Semantic Complexity)의 증가는 특징 구별(Feature Discrimination), 표현 학습(Representation Learning), 정규화(Regularization), 시각적으로 유사한 클래스 사이의 일반화 측면에서 더욱 큰 어려움을 발생시킨다.

CIFAR-100 분류 문제를 해결할 때는 고급 학습 전략(Advanced Training Strategy)의 중요성이 더욱 증가한다. 잔차 연결(Residual Connection), 강화된 데이터 증강(Stronger Augmentation), 가중치 감쇠(Weight Decay), 레이블 평활화(Label Smoothing), 학습률 스케줄링(Learning Rate Scheduling), 적절한 모델 용량(Model Capacity)은 일반화 성능을 향상시킬 수 있다. 실험적 비교(Experimental Comparison)에서는 가능한 한 개별 구성 변경을 분리하여 성능 개선이 특정 아키텍처 또는 최적화 결정에 기인하는지를 확인해야 한다.

ImageNet 방식의 분류 작업 흐름(ImageNet-style Classification Workflow)은 대규모 데이터셋(Large-scale Dataset), 고해상도 이미지(Higher-resolution Image), 광범위한 범주 공간(Category Space)과 관련된 추가적인 엔지니어링 요구사항을 도입한다. 일반적으로 사용되는 ImageNet-1K 벤치마크(Benchmark)는 1,000개의 범주에 걸쳐 약 128만 개의 학습 이미지를 포함한다. 이러한 규모의 학습에는 효율적인 이미지 로딩(Image Loading), 병렬 전처리(Parallel Preprocessing), 하드웨어 가속(Hardware Acceleration), 세심하게 조정된 최적화 전략이 필요하다.

대규모 분류 파이프라인(Large-scale Classification Pipeline)은 계산 처리량(Computational Throughput)과 효과적인 학습 사이의 균형을 유지해야 한다. 병렬 데이터 로딩(Parallel Data Loading), 메모리 효율적인 배치 처리(Memory-efficient Batching), 혼합 정밀도 학습(Mixed-precision Training), 분산 계산(Distributed Computation)은 학습 시간을 단축하고 가속기 활용률(Accelerator Utilization)을 향상시킬 수 있다. 학습률 웜업(Learning Rate Warmup)과 스케줄링은 최적화를 안정화하기 위해 자주 사용된다. 학습 시간과 계산 비용이 증가할수록 실험 추적(Experiment Tracking)과 체크포인트 관리(Checkpoint Management)의 중요성도 증가한다.

다중 클래스 분류(Multi-class Classification)는 각각의 이미지가 사전에 정의된 상호 배타적 클래스(Mutually Exclusive Class) 집합 중 정확히 하나의 범주에 속하는 학습 구성을 의미한다. 분류 헤드는 사용 가능한 범주에 대응하는 로짓 벡터(Logit Vector)를 생성한다. 소프트맥스 함수(Softmax Function)는 이러한 로짓을 정규화된 확률 분포(Normalized Probability Distribution)로 변환하며, 일반적으로 가장 높은 예측 점수를 가진 범주가 최종 출력(Final Output)으로 선택된다.

범주형 교차 엔트로피(Categorical Cross-entropy)는 다중 클래스 분류의 목적 함수(Objective Function)로 일반적으로 사용된다. 이 함수는 예측 클래스 분포(Predicted Class Distribution)와 실제 정답 레이블(Ground-truth Label) 사이의 차이를 측정하여 신경망이 올바른 범주에 더 높은 점수를 할당하도록 유도한다. 역전파(Backpropagation) 과정에서 기울기(Gradient)는 분류 헤드와 합성곱 백본을 통해 전달되며, 최적화 알고리즘(Optimizer)은 특징 표현과 결정 경계(Decision Boundary)를 개선한다.

다중 레이블 분류(Multi-label Classification)는 하나의 이미지가 동시에 여러 개의 유효한 의미론적 범주를 포함할 수 있는 상황을 다룬다. 다중 클래스 분류와 달리 대상 레이블(Target Label)은 상호 배타적이지 않다. 예를 들어, 하나의 이미지에 차량(Vehicle), 보행자(Pedestrian), 교통 신호(Traffic Signal)가 동시에 포함될 수 있다. 따라서 모델은 하나의 범주만 선택하는 것이 아니라 각각의 범주가 존재하는지 여부를 독립적으로 추정해야 한다.

다중 레이블 분류 헤드(Multi-label Classification Head)는 일반적으로 각각의 대상 범주에 대해 하나의 로짓(Logit)을 생성하며, 시그모이드 활성화 함수(Sigmoid Activation Function)는 개별 로짓을 확률 추정값(Probability Estimate)으로 변환한다. 이러한 예측을 최적화하기 위해 이진 교차 엔트로피(Binary Cross-entropy)가 일반적으로 사용된다. 결정 임계값(Decision Threshold)은 어떤 범주가 존재하는 것으로 판단할지를 결정하며, 클래스 빈도(Class Frequency), 정밀도 요구사항(Precision Requirement), 재현율 요구사항(Recall Requirement), 운영 목적(Operational Objective)에 따라 검증 데이터를 활용하여 조정할 수 있다.

클래스 불균형(Class Imbalance)은 특정 범주가 다른 범주보다 훨씬 높은 빈도로 나타날 때 추가적인 어려움을 발생시킨다. 불균형 데이터셋(Imbalanced Dataset)으로 학습된 CNN은 높은 전체 정확도(Overall Accuracy)를 달성하면서도 소수 클래스(Minority Class)에 대해서는 낮은 성능을 나타낼 수 있다. 이러한 동작은 산업 검사(Industrial Inspection), 의료 영상(Medical Imaging), 안전 관련 응용 분야(Safety-related Application)에서 특히 문제가 되며, 낮은 빈도로 발생하는 범주가 운영 측면에서 가장 중요한 상태를 나타낼 수 있기 때문이다.

불균형 분류(Imbalanced Classification)는 데이터 수준 전략(Data-level Strategy)과 알고리즘 수준 전략(Algorithm-level Strategy)을 통해 해결할 수 있다. 오버샘플링(Oversampling)은 소수 클래스의 데이터 비중을 증가시키며, 언더샘플링(Undersampling)은 지배적인 클래스의 영향력을 감소시킨다. 클래스 가중 손실 함수(Class-weighted Loss Function)와 초점 손실(Focal Loss)은 충분히 표현되지 않았거나 분류하기 어려운 샘플을 강조하도록 최적화 동작을 변경한다. 이러한 전략의 효과는 대표성을 갖는 검증 및 테스트 데이터 분포를 기반으로 평가해야 한다.

학습 루프(Training Loop)는 순전파(Forward Pass), 손실 계산(Loss Computation), 역전파(Backpropagation), 매개변수 갱신(Parameter Update)을 조정한다. 각각의 반복 과정(Iteration)에서 이미지의 미니배치(Mini-batch)가 CNN을 통해 처리되어 예측 결과를 생성한다. 손실 함수(Loss Function)는 예측 오차(Prediction Error)를 정량화하며, 최적화 알고리즘은 계산된 기울기를 사용하여 학습 가능한 매개변수(Trainable Parameter)를 갱신한다. 반복적인 학습 과정은 의미 있는 시각적 특성을 구별하는 모델의 능력을 점진적으로 향상시킨다.

모델 평가(Model Evaluation)는 학습된 분류기(Classifier)가 의도된 성능 요구사항(Performance Requirement)을 충족하는지를 판단한다. 정확도(Accuracy)는 올바른 예측에 대한 직관적인 측정값을 제공하며, 정밀도(Precision), 재현율(Recall), F1 점수(F1-score)는 분류 동작의 상호 보완적인 측면을 보여준다. 매크로 평균 평가 지표(Macro-averaged Metric)와 클래스별 성능(Per-class Performance)은 불균형 데이터셋에서 특히 중요하다. 이는 전체 정확도가 특정 클래스의 심각한 성능 저하를 감출 수 있기 때문이다.

혼동 행렬(Confusion Matrix)은 예측 범주(Predicted Category)와 실제 정답 레이블 사이의 관계를 구조적으로 표현한다. 이를 통해 어떤 범주가 빈번하게 혼동되는지, 특정 클래스에서 체계적인 인식 실패(Systematic Recognition Failure)가 발생하는지를 확인할 수 있다. 다중 레이블 분류에서는 각각의 범주에 대해 독립적인 이진 혼동 행렬(Binary Confusion Matrix)을 구성할 수 있으며, 이를 통해 거짓 양성(False Positive)과 거짓 음성(False Negative) 동작에 대한 더욱 상세한 분석이 가능하다.

오류 분석(Error Analysis)은 잘못된 예측의 근본적인 원인(Underlying Cause)을 조사함으로써 모델 평가를 확장한다. 잘못 분류된 이미지(Misclassified Image)는 모호한 시각적 특성(Ambiguous Visual Characteristic), 부정확한 주석(Inaccurate Annotation), 불충분한 해상도(Insufficient Resolution), 비정상적인 조명(Unusual Illumination), 부분 가림(Partial Occlusion), 익숙하지 않은 배경(Unfamiliar Background)을 포함할 수 있다. 이러한 실패 사례(Failure Case)를 조사하면 데이터셋 품질, 전처리, 데이터 증강, 모델 아키텍처, 학습 전략 중 어느 부분을 중심으로 개선해야 하는지를 판단할 수 있다.

신뢰할 수 있는 분류 파이프라인(Reliable Classification Pipeline)은 궁극적으로 학습된 시각적 표현(Learned Visual Representation), 재현 가능한 데이터 처리(Reproducible Data Processing), 적절한 학습 목적(Learning Objective), 체계적인 평가(Systematic Evaluation), 일관된 추론 동작(Consistent Inference Behavior)을 통합한다. CIFAR-10 기준 모델에서 시작하여 CIFAR-100, ImageNet 방식의 작업 흐름, 다중 클래스 분류, 다중 레이블 분류, 불균형 학습(Imbalanced Learning)으로 점진적으로 확장하는 과정은 CNN 기반 이미지 인식 시스템(CNN-based Image Recognition System)을 개발하기 위한 실용적인 기반을 확립한다.

## 09.01 CIFAR10 CNN Baseline [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

CIFAR-10은 이미지 분류(Image Classification)에서 합성곱 신경망(Convolutional Neural Networks, CNNs)을 개발하고 평가하기 위해 널리 사용되는 벤치마크 데이터셋(Benchmark Dataset)이다. 상대적으로 작은 이미지 해상도(Image Resolution), 균형 잡힌 클래스 분포(Balanced Class Distribution), 관리 가능한 데이터셋 규모(Dataset Size)는 재현 가능한 분류 기준 모델(Classification Baseline)을 확립하는 데 적합하다. CIFAR-10 CNN 기준 모델은 특징 추출(Feature Extraction), 지도학습(Supervised Learning), 최적화(Optimization), 일반화(Generalization)를 이해하기 위한 실용적인 기반을 제공한다.

CIFAR-10 데이터셋은 32×32 픽셀의 공간 해상도(Spatial Resolution)와 3개의 RGB 채널을 가진 60,000개의 컬러 이미지(Color Image)로 구성된다. 이러한 이미지는 비행기(Airplane), 자동차(Automobile), 새(Bird), 고양이(Cat), 사슴(Deer), 개(Dog), 개구리(Frog), 말(Horse), 선박(Ship), 트럭(Truck)이라는 10개의 상호 배타적 범주(Mutually Exclusive Category)로 분류된다. 각 범주는 6,000개의 이미지를 포함하며, 이 중 5,000개는 공식 학습 데이터셋(Official Training Dataset)에, 1,000개는 공식 테스트 데이터셋(Official Test Dataset)에 할당된다.

상대적으로 작은 이미지 해상도에도 불구하고 CIFAR-10은 의미 있는 시각 인식 과제(Visual Recognition Challenge)를 제공한다. 이미지에는 객체 방향(Object Orientation), 조명(Illumination), 배경 복잡도(Background Complexity), 크기(Scale), 외관(Appearance)의 다양한 변화가 존재한다. 고양이와 개 또는 자동차와 트럭과 같은 특정 범주는 유사한 시각적 특성(Visual Characteristic)을 공유한다. 이러한 유사성으로 인해 CNN은 단순한 색상이나 질감 패턴(Texture Pattern)에만 의존하지 않고 판별적 표현(Discriminative Representation)을 학습해야 한다.

기준 모델(Baseline Model)은 이후의 개선 효과를 평가할 수 있는 참조 구현(Reference Implementation)을 의미한다. 기준 모델의 주요 목적은 반드시 가능한 최고의 분류 정확도(Classification Accuracy)를 달성하는 것이 아니라 신뢰할 수 있는 실험적 출발점(Experimental Starting Point)을 확립하는 것이다. 기준 모델은 명확하게 정의된 아키텍처(Architecture), 표준화된 전처리 연산(Standardized Preprocessing Operation), 일관된 학습 구성(Training Configuration), 재현 가능한 평가 절차(Reproducible Evaluation Procedure)를 적용해야 한다.

데이터셋 준비(Dataset Preparation)는 공식 CIFAR-10 학습 및 테스트 데이터셋을 로딩하는 것에서 시작된다. 50,000개의 학습 이미지 중 일부를 검증용으로 분리하여 45,000개의 이미지로 구성된 학습 하위 집합(Training Subset)과 5,000개의 이미지로 구성된 검증 하위 집합(Validation Subset)을 생성할 수 있다. 계층적 샘플링(Stratified Sampling)은 균형 잡힌 클래스 분포를 유지하는 데 도움이 된다. 공식 테스트 데이터셋에 포함된 10,000개의 이미지는 모델 개발(Model Development) 및 하이퍼파라미터 선택(Hyperparameter Selection) 과정으로부터 독립적으로 유지되어야 한다.

이미지 전처리(Image Preprocessing)는 원본 픽셀값(Original Pixel Value)을 CNN 계산에 적합한 수치 표현(Numerical Representation)으로 변환한다. 픽셀 강도(Pixel Intensity)는 일반적으로 0에서 255까지의 정수값(Integer Value)에서 0과 1 사이의 부동소수점 값(Floating-point Value)으로 변환된다. 이후 학습 하위 집합에서 계산한 평균(Mean)과 표준편차(Standard Deviation) 또는 명시적으로 문서화된 참조 구성(Reference Configuration)을 사용하여 채널별 정규화(Channel-wise Normalization)를 적용할 수 있다.

데이터 증강(Data Augmentation)은 일반화 성능을 향상시키기 위해 학습 이미지에 제어된 변화(Controlled Variation)를 도입한다. CIFAR-10에서는 무작위 수평 반전(Random Horizontal Flipping)과 4픽셀 패딩(Four-pixel Padding)을 적용한 무작위 자르기(Random Cropping)가 일반적으로 사용된다. 이러한 변환(Transformation)은 원래 이미지의 크기를 유지하면서 공간적 다양성(Spatial Diversity)을 증가시킨다. 검증 및 테스트 이미지에는 일반적으로 학습에 특화된 무작위 변환 없이 결정론적 전처리(Deterministic Preprocessing)를 적용해야 한다.

일반적인 CIFAR-10 기준 CNN은 여러 개의 순차적 합성곱 블록(Sequential Convolutional Block)을 사용하여 구축할 수 있다. 각각의 블록은 일반적으로 합성곱 계층(Convolutional Layer), 비선형 활성화 함수(Nonlinear Activation Function), 공간 다운샘플링 연산(Spatial Downsampling Operation)으로 구성된다. 신경망은 공간 차원(Spatial Dimension)을 감소시키면서 특징 채널(Feature Channel)의 수를 점진적으로 증가시킨다. 이러한 아키텍처는 원시 픽셀 정보(Raw Pixel Information)를 점차 추상화된 시각적 표현(Visual Representation)으로 변환할 수 있도록 한다.

초기 합성곱 계층(Initial Convolutional Layer)은 3개의 색상 채널(Color Channel)과 32×32의 공간 차원을 포함하는 입력 텐서(Input Tensor)를 수신한다. 32개의 필터(Filter), 3×3의 커널 크기(Kernel Size), 1의 스트라이드(Stride), 적절한 패딩(Padding)을 적용한 합성곱 연산(Convolution Operation)은 공간 해상도를 유지하면서 32개의 특징 맵(Feature Map)을 생성한다. 이러한 필터는 경계(Edge), 색상 전이(Color Transition), 방향성 기울기(Directional Gradient), 기본적인 질감 패턴(Elementary Texture Pattern)을 포함하는 지역적 시각 특성(Local Visual Characteristic)을 학습한다.

비선형 활성화 함수(Nonlinear Activation Function)는 CNN이 시각적 특징 사이의 복잡한 관계(Complex Relationship)를 표현할 수 있도록 한다. 정류 선형 유닛(Rectified Linear Unit, ReLU)은 계산의 단순성(Computational Simplicity)과 기울기 기반 최적화(Gradient-based Optimization)에서의 효과성으로 인해 기준 아키텍처에서 자주 선택된다. 비선형 활성화 함수가 존재하지 않는다면 연속적인 합성곱 변환(Convolutional Transformation)의 표현 능력(Expressive Capability)은 상당히 제한될 것이다.

배치 정규화(Batch Normalization)는 학습 안정성(Training Stability)을 향상시키기 위해 합성곱 블록에 통합할 수 있다. 배치 정규화는 학습 과정에서 미니배치 통계량(Mini-batch Statistics)을 사용하여 중간 활성화값(Intermediate Activation)을 정규화하며, 추론을 위해 이동 통계량(Running Statistics)을 유지한다. 학습 가능한 크기 조정 및 이동 매개변수(Learnable Scaling and Shifting Parameter)는 표현의 유연성(Representational Flexibility)을 보존한다. 일반적인 기준 모델 구성에서는 합성곱 연산과 ReLU 활성화 함수 사이에 배치 정규화를 배치한다.

공간 다운샘플링(Spatial Downsampling)은 일반적으로 2×2의 커널 크기와 2의 스트라이드를 사용하는 최대 풀링(Max Pooling)을 통해 수행된다. 이러한 연산은 가장 강한 지역 활성화값(Local Activation)을 유지하면서 특징 맵의 차원을 감소시킨다. 연속적인 풀링 연산(Pooling Operation)은 원래의 공간 해상도를 32×32에서 16×16, 8×8, 최종적으로 4×4까지 감소시킬 수 있으며, 이를 통해 신경망의 심층 계층(Deep Layer)에서 요구되는 계산 자원(Computational Requirement)을 줄일 수 있다.

공간 차원이 감소함에 따라 특징 채널의 수는 32개에서 64개, 그리고 128개로 점진적으로 증가할 수 있다. 이러한 구성은 계산 복잡도(Computational Complexity)를 제어하면서 심층 계층이 더욱 광범위한 시각적 패턴(Visual Pattern)을 추출할 수 있도록 한다. 초기 계층(Early Layer)은 주로 지역적 구조(Local Structure)를 표현하는 반면, 심층 계층은 이러한 구조를 결합하여 객체 범주(Object Category)와 관련된 더욱 판별적인 표현(Discriminative Representation)을 형성한다.

분류 헤드(Classification Head)는 최종 합성곱 특징 맵(Final Convolutional Feature Map)을 범주별 예측 점수(Category-specific Prediction Score)로 변환한다. 128개의 채널과 4×4의 공간 차원을 포함하는 특징 텐서(Feature Tensor)는 평탄화(Flattening)를 통해 2,048개의 요소를 가진 벡터(Vector)로 변환할 수 있다. 대안으로 전역 평균 풀링(Global Average Pooling)을 사용하여 각각의 특징 맵을 단일 값으로 축소함으로써 분류 매개변수(Classification Parameter)의 수가 더 적은 간결한 128차원 표현(128-dimensional Representation)을 생성할 수 있다.

완전 연결 출력 계층(Fully Connected Output Layer)은 CIFAR-10의 10개 범주에 대응하는 10개의 로짓(Logit)을 생성한다. 이러한 로짓은 직접적으로 해석 가능한 확률(Probability)이 아니라 정규화되지 않은 분류 점수(Unnormalized Classification Score)를 나타낸다. 추론(Inference) 과정에서는 소프트맥스 함수(Softmax Function)를 사용하여 로짓을 정규화된 확률 분포(Normalized Probability Distribution)로 변환할 수 있다. 가장 높은 로짓 또는 소프트맥스 확률에 대응하는 범주가 예측 클래스(Predicted Class)가 된다.

교차 엔트로피 손실(Cross-entropy Loss)은 CIFAR-10 분류를 위한 표준 최적화 목적 함수(Optimization Objective)를 제공한다. 이 함수는 예측 클래스 분포(Predicted Class Distribution)와 실제 정답 범주(Ground-truth Category) 사이의 차이를 측정한다. 모델이 올바른 클래스에 더 높은 확률을 할당할수록 손실값(Loss Value)은 감소한다. 프레임워크 구현(Framework Implementation)은 일반적으로 로그 소프트맥스(Log-softmax)와 음의 로그 가능도(Negative Log-likelihood)를 내부적으로 결합하므로 원시 로짓(Raw Logit)을 직접 입력할 수 있다.

최적화 알고리즘(Optimizer)은 역전파(Backpropagation)를 통해 획득한 기울기(Gradient)에 따라 CNN의 학습 가능한 매개변수(Trainable Parameter)를 갱신한다. 모멘텀(Momentum)을 적용한 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 Adam은 기준 모델 실험에서 일반적으로 선택되는 최적화 알고리즘이다. Adam은 적응적 매개변수 갱신(Adaptive Parameter Update)을 제공하는 반면, 모멘텀을 적용한 SGD는 제어된 학습률 구성(Learning Rate Configuration)에서 최적화 동역학(Optimization Dynamics)과 일반화 성능을 조사하기 위한 전통적인 참조 방법을 제공한다.

예시적인 기준 모델 구성(Illustrative Baseline Configuration)은 128의 배치 크기(Batch Size), 0.001의 초기 학습률(Initial Learning Rate)을 사용하는 Adam, 약 50회의 학습 에포크(Training Epoch)를 적용할 수 있다. 과도한 매개변수 증가(Excessive Parameter Growth)를 억제하기 위해 가중치 감쇠(Weight Decay)를 도입할 수 있다. 이러한 값은 보편적으로 최적화된 설정(Universally Optimal Setting)이 아니라 실험적 출발점을 나타낸다. 설정의 적합성은 아키텍처, 데이터 증강, 최적화 동작(Optimization Behavior), 가용 계산 자원(Computational Resource)에 따라 달라진다.

학습 루프(Training Loop)는 이미지의 미니배치(Mini-batch)를 신경망을 통해 반복적으로 처리한다. 각각의 반복 과정(Iteration)에서 순전파(Forward Pass)는 분류 로짓(Classification Logit)을 생성하고, 손실 함수(Loss Function)는 예측 오차(Prediction Error)를 계산하며, 역전파는 매개변수 기울기(Parameter Gradient)를 계산한다. 이후 최적화 알고리즘은 신경망 매개변수(Network Parameter)를 갱신한다. 의도하지 않은 기울기 누적(Gradient Accumulation)을 방지하기 위해 각각의 최적화 단계(Optimization Step) 사이에서 기울기를 적절하게 초기화해야 한다.

검증(Validation)은 각각의 학습 에포크가 종료된 이후 또는 사전에 정의된 간격(Predefined Interval)에 따라 수행된다. 모델은 평가 모드(Evaluation Mode)로 전환되어 드롭아웃(Dropout)이 비활성화되고 배치 정규화는 저장된 이동 통계량을 사용한다. 검증 과정에서는 기울기 계산(Gradient Computation)이 필요하지 않다. 검증 손실(Validation Loss)과 분류 정확도(Classification Accuracy)를 기록하면 전체 학습 과정에서 일반화 동작(Generalization Behavior)을 체계적으로 관찰할 수 있다.

학습 및 검증 곡선(Training and Validation Curve)은 기준 모델에 대한 중요한 진단 정보(Diagnostic Information)를 제공한다. 학습 손실(Training Loss)이 감소하면서 검증 정확도(Validation Accuracy)가 향상되는 것은 일반적으로 효과적인 학습(Effective Learning)이 이루어지고 있음을 나타낸다. 학습 성능과 검증 성능 사이의 차이가 증가하면 과적합(Overfitting)이 발생하고 있음을 의미할 수 있다. 반대로 두 데이터셋에서 지속적으로 낮은 성능이 나타나면 과소적합(Underfitting), 불충분한 모델 용량(Insufficient Model Capacity), 부적절한 최적화 설정(Unsuitable Optimization Setting)을 나타낼 수 있다.

정규화 기법(Regularization Technique)은 기준 CNN의 일반화 능력(Generalization Capability)을 향상시킬 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 데이터 증강(Data Augmentation)은 학습 샘플(Training Sample)에 대한 서로 다른 형태의 과도한 의존성을 감소시킨다. 그러나 지나치게 강한 정규화(Overly Aggressive Regularization)는 신경망이 유용한 표현(Useful Representation)을 학습하는 것을 방해할 수 있다. 기준 모델 실험에서는 각각의 기법이 제공하는 개별적인 기여도(Individual Contribution)를 구별할 수 있도록 이러한 기법을 체계적으로 도입해야 한다.

모델 체크포인트 저장(Model Checkpointing)은 학습 과정에서 선택된 단계의 신경망 매개변수를 보존한다. 최적 체크포인트(Best Checkpoint)는 검증 정확도 또는 검증 손실을 기준으로 결정할 수 있으며, 마지막 체크포인트(Last Checkpoint)는 최종 학습 상태(Final Training State)를 나타낸다. 최적화 알고리즘 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State), 에포크 정보(Epoch Information), 구성 매개변수(Configuration Parameter)를 저장하면 학습 재개(Training Resumption)와 재현 가능한 실험 비교(Reproducible Experimental Comparison)를 지원할 수 있다.

분류 정확도(Classification Accuracy)는 균형 잡힌 CIFAR-10 데이터셋의 주요 평가 지표(Primary Evaluation Metric)이다. 이는 전체 이미지 중 올바른 범주에 할당된 이미지의 비율을 나타낸다. 그러나 전체 정확도(Overall Accuracy)만으로는 개별 클래스 사이의 인식 성능(Recognition Performance) 차이를 확인할 수 없다. 클래스별 정확도(Per-class Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-score), 혼동 행렬(Confusion Matrix)은 기준 모델의 강점과 한계에 대한 추가적인 정보를 제공한다.

오류 분석(Error Analysis)은 잘못 분류된 테스트 이미지(Misclassified Test Image)를 조사하고 반복적으로 발생하는 실패 패턴(Recurring Failure Pattern)을 식별하는 과정이다. 예를 들어, 고양이와 개 사이의 혼동은 유사한 질감, 객체 형태(Object Shape), 제한된 이미지 해상도에서 발생할 수 있다. 자동차와 트럭 사이의 혼동은 서로 중첩되는 구조적 특성(Overlapping Structural Characteristic)에서 발생할 수 있다. 이러한 관찰 결과는 특징 추출, 아키텍처 설계(Architecture Design), 학습 전략(Training Strategy)의 후속 개선 방향을 설정하는 데 도움이 된다.

실험 재현성(Experimental Reproducibility)을 확보하려면 무작위 시드(Random Seed), 데이터셋 분할(Dataset Partition), 전처리 구성(Preprocessing Configuration), 모델 초기화(Model Initialization), 소프트웨어 환경(Software Environment)을 일관되게 관리해야 한다. 하드웨어 특성(Hardware Characteristic)과 수치 계산 설정(Numerical Computation Setting)도 문서화해야 한다. 서로 다른 플랫폼에서 완전한 결정론적 동작(Complete Determinism)을 항상 달성할 수 있는 것은 아니지만, 반복 실험(Repeated Experiment)을 통해 기준 모델의 성능과 변동성(Variability)에 대한 더욱 신뢰할 수 있는 추정값을 확보할 수 있다.

계산 효율성(Computational Efficiency)은 분류 정확도와 함께 평가되어야 한다. 매개변수 수(Parameter Count), 부동소수점 연산량(Floating-point Operations, FLOPs), 학습 소요 시간(Training Duration), 메모리 사용량(Memory Consumption), 추론 지연 시간(Inference Latency)은 CNN의 실질적인 계산 비용(Practical Computational Cost)을 나타낸다. 특히 후속 실험이 자원 제약 환경(Resource-constrained Environment)이나 엣지 컴퓨팅 환경(Edge Computing Environment)을 대상으로 하는 경우, 만족스러운 정확도를 가진 경량 아키텍처(Compact Architecture)가 훨씬 큰 신경망보다 더욱 유용한 기준 모델을 제공할 수 있다.

CIFAR-10 CNN 기준 모델은 궁극적으로 더욱 발전된 이미지 분류 작업 흐름(Advanced Image Classification Workflow)을 위한 제어된 실험적 기반(Controlled Experimental Foundation)을 확립한다. 기준 아키텍처(Baseline Architecture)와 학습 파이프라인(Training Pipeline)에 대한 검증이 완료되면 잔차 연결(Residual Connection), 고급 데이터 증강(Advanced Augmentation), 학습률 스케줄링(Learning Rate Scheduling), 현대적 CNN 백본(Modern CNN Backbone)과 같은 개선 방법을 조사할 수 있다. 이러한 체계적인 발전 과정(Systematic Progression)은 후속 CIFAR-100 실험과 대규모 ImageNet 방식의 분류 작업 흐름(Large-scale ImageNet-style Classification Workflow)을 지원한다.

## 09.02 CIFAR100 Advanced Training [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

CIFAR-100은 더욱 크고 다양한 의미론적 공간(Semantic Space)을 도입함으로써 CIFAR-10의 상대적으로 단순한 범주 구조(Category Structure)를 넘어 이미지 분류 문제(Image Classification Problem)를 확장한다. 이는 소규모 분류 실험(Small-scale Classification Experiment)과 대규모 ImageNet 학습 작업 흐름(Large-scale ImageNet Training Workflow) 사이의 중간 벤치마크(Intermediate Benchmark)를 제공한다. CIFAR-100의 고급 학습(Advanced Training)에서는 특징 판별(Feature Discrimination), 아키텍처 용량(Architectural Capacity), 최적화 안정성(Optimization Stability), 일반화(Generalization)에 더욱 세심한 주의가 필요하다.

CIFAR-100 데이터셋(Dataset)은 32×32 픽셀의 공간 해상도(Spatial Resolution)를 가진 60,000개의 RGB 이미지로 구성된다. 이러한 이미지는 100개의 세부 클래스(Fine-grained Class)로 분류되며, 각각 5개의 세부 클래스를 포함하는 20개의 상위 클래스(Superclass)로 구성된다. 각각의 세부 클래스에는 공식 학습 이미지(Official Training Image) 500개와 공식 테스트 이미지(Official Test Image) 100개를 포함하여 총 600개의 이미지가 존재한다. 이러한 구조는 세부 의미론적 레이블(Fine-grained Semantic Label)과 상위 수준의 의미론적 레이블(Coarse-grained Semantic Label)을 모두 제공한다.

CIFAR-10과 비교하면 CIFAR-100은 동일한 전체 이미지 수를 가지고 있음에도 불구하고 범주별 학습 샘플(Training Sample)의 수가 상당히 적다. 클래스 수의 증가는 더욱 복잡한 결정 경계(Decision Boundary)를 형성하며, 시각적으로 관련된 범주 사이에서 혼동(Confusion)이 발생할 가능성을 증가시킨다. 따라서 CNN은 개별 학습 샘플에 대한 과도한 암기(Excessive Memorization)를 방지하면서 더욱 판별적인 특징 표현(Discriminative Feature Representation)을 개발해야 한다.

데이터셋 준비(Dataset Preparation)는 독립적인 학습(Training), 검증(Validation), 테스트(Test) 하위 집합을 확립해야 한다. 공식 학습 데이터셋에 계층적 분할(Stratified Partition)을 적용하면 균형 잡힌 클래스 분포(Balanced Class Distribution)를 유지하면서 45,000개의 이미지를 학습에, 5,000개의 이미지를 검증에 할당할 수 있다. 편향되지 않은 최종 평가(Unbiased Final Evaluation)를 보장하기 위해 공식 테스트 데이터셋은 하이퍼파라미터 선택(Hyperparameter Selection), 아키텍처 비교(Architecture Comparison), 체크포인트 결정(Checkpoint Decision) 과정으로부터 독립적으로 유지되어야 한다.

이미지 전처리(Image Preprocessing)는 일반적으로 텐서 변환(Tensor Conversion)과 학습 하위 집합(Training Subset)에서 계산한 통계량(Statistics) 또는 문서화된 참조 구성(Reference Configuration)을 사용하는 채널별 정규화(Channel-wise Normalization)를 포함한다. CIFAR-100 이미지는 제한된 공간 해상도를 가지므로 전처리 과정에서 유용한 시각적 세부 정보(Informative Visual Detail)를 보존해야 한다. 불필요한 크기 조정(Resizing)이나 과도한 보간(Interpolation)은 추가적인 의미 있는 정보를 제공하지 않으면서 인위적인 패턴(Artificial Pattern)을 생성할 수 있다.

CIFAR-10에서 CIFAR-100으로 전환할 때 아키텍처 선택(Architecture Selection)은 특히 중요해진다. 얕은 CNN(Shallow CNN)은 100개의 범주를 효과적으로 구별하기 위한 충분한 표현 능력(Representational Capacity)을 갖추지 못할 수 있다. 잔차 신경망(Residual Network), WideResNet, DenseNet, 적절하게 수정된 현대적 CNN 백본(Modern CNN Backbone)은 더욱 깊은 계산 구조(Computational Structure), 향상된 정보 전파(Information Propagation), 증가된 채널 용량(Channel Capacity)을 통해 더욱 강력한 특징 추출 능력(Feature Extraction Capability)을 제공한다.

잔차 연결(Residual Connection)은 정보와 기울기(Gradient)가 지름길 경로(Shortcut Pathway)를 통해 전달될 수 있도록 함으로써 고급 CNN 학습을 지원한다. 잔차 블록(Residual Block)은 각각의 단계에서 완전히 새로운 변환(Transformation)을 학습하는 대신 기존 특징 표현에 대한 수정 사항(Modification)을 학습한다. 이러한 아키텍처 원리(Architectural Principle)는 더욱 깊은 신경망(Deep Network)의 최적화 동작(Optimization Behavior)을 개선하며, 복잡한 분류 작업(Complex Classification Task)을 위한 더욱 풍부한 계층적 특징(Hierarchical Feature)의 개발을 가능하게 한다.

ImageNet을 위해 처음 설계된 CNN 아키텍처는 CIFAR-100의 작은 입력 해상도(Input Resolution)에 적합하도록 신중하게 수정되어야 한다. 초기 합성곱 커널(Initial Convolutional Kernel)의 크기가 크거나 초기 다운샘플링(Early Downsampling)이 과도하면 중요한 공간 정보(Spatial Information)가 제거될 수 있다. 초기 합성곱을 3×3 커널로 대체하고, 스트라이드(Stride)를 1로 설정하며, 초기 최대 풀링(Initial Max Pooling) 연산을 제거하는 것은 ResNet 방식의 아키텍처(ResNet-style Architecture)를 수정할 때 일반적으로 적용되는 방법이다.

분류 헤드(Classification Head)는 CIFAR-100의 세부 범주에 대응하는 100개의 출력 로짓(Output Logit)을 생성해야 한다. 전역 평균 풀링(Global Average Pooling)은 최종 완전 연결 계층(Fully Connected Layer) 이전에 공간 특징 맵(Spatial Feature Map)을 간결한 표현(Compact Representation)으로 집계할 수 있다. 출력 범주의 수가 증가하면 추가적인 매개변수(Parameter)가 도입되지만, 주요 과제는 여전히 합성곱 백본(Convolutional Backbone) 내부에서 충분히 판별적인 표현을 학습하는 것이다.

데이터 증강(Data Augmentation)은 각각의 범주가 상대적으로 적은 학습 샘플을 포함하는 CIFAR-100의 일반화 성능(Generalization Performance)을 향상시키는 데 핵심적인 역할을 한다. 무작위 수평 반전(Random Horizontal Flipping), 패딩을 적용한 무작위 자르기(Padded Random Cropping), 색상 변동(Color Jittering), 제어된 기하학적 변환(Controlled Geometric Transformation)은 신경망이 다양한 시각적 조건(Visual Condition)을 경험하도록 한다. 과도한 변환은 관련 범주를 구별하는 데 필요한 미세한 특성(Subtle Characteristic)을 제거할 수 있으므로 데이터 증강 강도(Augmentation Strength)는 신중하게 선택해야 한다.

Mixup은 두 이미지와 각각에 대응하는 레이블(Label)의 가중 결합(Weighted Combination)을 통해 새로운 학습 샘플을 생성하는 고급 데이터 증강 전략(Advanced Augmentation Strategy)을 제공한다. 신경망은 개별적인 범주 할당(Discrete Category Assignment)으로부터만 학습하는 대신 보간된 목표 분포(Interpolated Target Distribution)로부터 학습한다. 이러한 접근 방식은 더욱 부드러운 결정 경계(Smoother Decision Boundary)를 형성하고, 과도한 예측 신뢰도(Excessive Prediction Confidence)를 감소시키며, 시각적으로 유사한 범주 사이의 일반화 성능을 향상시킬 수 있다.

CutMix는 하나의 학습 이미지에서 직사각형 영역(Rectangular Region)을 다른 이미지의 영역으로 대체하는 대안적인 데이터 증강 메커니즘(Alternative Augmentation Mechanism)을 도입한다. 목표 분포(Target Distribution)는 각각의 이미지가 기여하는 상대적 면적(Relative Area)에 따라 조정된다. 전역 픽셀 보간(Global Pixel Interpolation)과 달리 CutMix는 많은 지역적 시각 구조(Localized Visual Structure)를 보존하며, CNN이 단일 지배적 특징(Dominant Feature)에 의존하는 대신 판별적인 객체 영역(Discriminative Object Region)을 인식하도록 유도한다.

RandAugment와 관련된 자동화 데이터 증강 전략(Automated Augmentation Strategy)은 학습 다양성(Training Diversity)을 증가시키기 위한 추가적인 메커니즘을 제공한다. 이러한 방법은 설정 가능한 증강 강도(Configurable Augmentation Strength)를 사용하여 다양한 이미지 변환(Image Transformation)의 조합을 적용한다. 효과성(Effectiveness)은 선택된 연산(Operation)과 변환 크기 설정(Magnitude Setting)에 따라 달라진다. CIFAR-100과 같은 저해상도 데이터셋(Low-resolution Dataset)에서는 필수적인 시각 정보(Essential Visual Information)가 손실되지 않도록 변환 과정을 모니터링해야 한다.

교차 엔트로피 손실(Cross-entropy Loss)은 CIFAR-100 다중 클래스 분류(Multi-class Classification)의 표준 최적화 목적 함수(Optimization Objective)로 유지된다. 레이블 평활화(Label Smoothing)는 정답이 아닌 범주(Non-target Category)에 소량의 확률 질량(Probability Mass)을 할당하여 목표 분포를 수정할 수 있다. 이러한 기법은 지나치게 높은 신뢰도를 가진 예측(Overly Confident Prediction)을 억제하고 일반화 성능을 향상시킬 수 있다. 그러나 강한 레이블 평활화를 Mixup 또는 CutMix와 결합할 때는 과도한 목표 분포 완화(Excessive Target Softening)를 방지하기 위해 신중한 조정이 필요하다.

모멘텀(Momentum)을 적용한 확률적 경사 하강법(Stochastic Gradient Descent, SGD)은 고급 CIFAR-100 학습에서 널리 사용되는 최적화 전략(Optimization Strategy)을 제공한다. 모멘텀은 일관된 기울기 방향(Consistent Gradient Direction)을 누적하고 매개변수 갱신(Parameter Update) 과정에서 발생하는 진동(Oscillation)을 감소시키는 데 도움이 된다. AdamW는 적응적 학습률(Adaptive Learning Rate)과 분리된 가중치 감쇠(Decoupled Weight Decay)를 통해 대안적인 방법을 제공한다. 최적화 알고리즘 비교(Optimizer Comparison)에서는 수렴 속도(Convergence Speed), 최종 검증 정확도(Final Validation Accuracy), 안정성(Stability), 하이퍼파라미터 설정에 대한 민감도(Sensitivity)를 고려해야 한다.

학습률 스케줄링(Learning Rate Scheduling)은 더욱 깊은 CNN 아키텍처를 장기간 학습할 때 필수적이다. 상대적으로 높은 학습률(Learning Rate)은 초기 최적화(Early Optimization) 과정에서 빠른 탐색(Rapid Exploration)을 지원하며, 점진적으로 감소하는 학습률은 더욱 정교한 매개변수 갱신을 가능하게 한다. 다단계 감쇠(Multi-step Decay)와 코사인 어닐링(Cosine Annealing)은 전체 학습 기간(Training Duration)에 맞추어 학습률을 조정하는 대표적인 스케줄링 전략(Scheduling Strategy)이다.

학습률 웜업(Learning Rate Warmup)은 초기 학습 반복(Training Iteration) 또는 에포크(Epoch) 동안 학습률을 점진적으로 증가시키는 방법이다. 이러한 접근 방식은 신경망 가중치(Network Weight)와 정규화 통계량(Normalization Statistics)이 아직 형성되고 있는 단계에서 불안정한 매개변수 갱신(Unstable Parameter Update)을 감소시킬 수 있다. 웜업(Warmup)은 큰 배치 크기(Large Batch Size), 심층 아키텍처(Deep Architecture), 높은 초기 학습률(Initial Learning Rate)을 사용할 때 특히 유용하지만, 그 효과는 전체 최적화 구성(Optimization Configuration)에 따라 달라진다.

예시적인 고급 학습 구성(Illustrative Advanced Training Configuration)은 CIFAR에 맞게 수정된 잔차 신경망(CIFAR-adapted Residual Network), 128의 배치 크기(Batch Size), 0.9의 모멘텀을 적용한 SGD, 0.1의 초기 학습률, 약 200회의 학습 에포크를 사용할 수 있다. 이러한 구성에는 코사인 어닐링과 가중치 감쇠(Weight Decay)를 통합할 수 있다. 이러한 값은 보편적으로 최적화된 하이퍼파라미터(Universally Optimal Hyperparameter)나 성능이 보장된 설정(Guaranteed Performance Setting)이 아니라 실험적 출발점(Experimental Starting Point)을 나타낸다.

아키텍처 용량과 학습 기간이 증가함에 따라 정규화(Regularization)의 중요성도 증가한다. 가중치 감쇠는 과도한 매개변수 크기(Excessive Parameter Magnitude)를 억제하는 반면, 드롭아웃(Dropout)은 학습 과정에서 선택된 활성화값(Activation)을 무작위로 비활성화한다. 확률적 깊이(Stochastic Depth)는 선택된 잔차 분기(Residual Branch)를 일시적으로 우회함으로써 잔차 아키텍처에 추가적인 정규화 효과를 제공할 수 있다. 이러한 메커니즘은 데이터 증강 강도 및 모델 용량(Model Capacity)과 함께 조정되어야 한다.

혼합 정밀도 학습(Mixed-precision Training)은 적합한 연산을 낮은 정밀도의 수치 형식(Lower-precision Numerical Format)으로 수행함으로써 계산 처리량(Computational Throughput)을 향상시키고 가속기 메모리 사용량(Accelerator Memory Consumption)을 감소시킬 수 있다. 더 높은 수치적 안정성(Numerical Stability)이 필요한 연산은 높은 정밀도(Higher Precision)로 유지할 수 있다. FP16을 사용하는 경우 기울기 스케일링(Gradient Scaling)은 수치적 언더플로(Numerical Underflow)를 방지하는 데 도움이 된다. BF16은 해당 형식의 효율적인 계산을 지원하는 하드웨어에서 대안적인 방법을 제공할 수 있다.

CIFAR-100의 계층적 레이블 구조(Hierarchical Label Structure)는 보조 학습 목적(Supplementary Learning Objective)을 도입할 수 있는 기회를 제공한다. CNN은 100개의 세부 클래스와 20개의 상위 클래스에 대응하는 독립적인 분류 헤드(Separate Classification Head)를 갖도록 구성할 수 있다. 세부 분류 손실(Fine-grained Classification Loss)과 상위 수준 분류 손실(Coarse-grained Classification Loss)을 결합하면 백본이 세부적인 범주 차이(Detailed Category Distinction)와 더욱 광범위한 의미론적 관계(Semantic Relationship)를 모두 포착하는 표현을 학습하도록 유도할 수 있다.

검증 절차(Validation Procedure)는 분류 정확도(Classification Accuracy), 교차 엔트로피 손실, 학습 성능과 검증 성능 사이의 일반화 격차(Generalization Gap)를 모니터링해야 한다. Mixup 또는 CutMix를 적용하는 경우 혼합 목표(Mixed Target)를 기준으로 계산한 학습 정확도(Training Accuracy)는 일반적인 검증 정확도(Validation Accuracy)와 직접적으로 비교하기 어려울 수 있다. 변형되지 않은 학습 샘플(Unmodified Training Sample)을 별도로 평가하면 모델의 학습 동작(Learning Behavior)을 더욱 일관되게 이해할 수 있다.

모델 체크포인트 저장(Model Checkpointing)은 사전에 정의된 검증 지표(Predefined Validation Metric)에 따라 가장 우수한 성능을 나타내는 신경망을 보존해야 한다. 최적화 알고리즘 상태(Optimizer State), 스케줄러 상태(Scheduler State), 에포크 정보(Epoch Information), 난수 생성기 상태(Random Number Generator State)를 저장하면 재현 가능한 학습 재개(Reproducible Training Resumption)를 지원할 수 있다. 최종 테스트 평가(Final Test Evaluation)는 테스트 성능에 기반한 추가적인 하이퍼파라미터 조정 없이 선택된 체크포인트(Selected Checkpoint)를 사용해야 하며, 이를 통해 평가 과정의 독립성(Evaluation Independence)을 유지할 수 있다.

Top-1 정확도(Top-1 Accuracy)는 CIFAR-100 분류 성능(Classification Performance)의 주요 측정 지표(Primary Measure)를 제공하며, Top-5 정확도(Top-5 Accuracy)는 올바른 범주가 가장 높은 점수를 가진 5개의 예측 결과에 포함되는지를 나타낸다. 이러한 지표 사이의 차이는 신경망이 관련 후보 범주(Candidate Category)를 빈번하게 식별하면서도 가장 적절한 세부 클래스를 결정하는 데 어려움을 겪고 있는지를 보여줄 수 있다. 클래스별 평가 지표(Per-class Metric)는 추가적인 진단 정보(Diagnostic Information)를 제공한다.

혼동 행렬 분석(Confusion Matrix Analysis)은 CIFAR-100이 의미론적으로 관련된 많은 범주를 포함하고 있으므로 특히 중요하다. 오류(Error)는 개별 상위 클래스 내부와 서로 다른 상위 클래스 사이에서 조사할 수 있다. 동일한 상위 클래스에 속하는 범주 사이에서 빈번한 혼동이 발생하면 세부 특징 판별(Fine-grained Discrimination)이 불충분함을 나타낼 수 있다. 반면 서로 관련되지 않은 상위 클래스 사이에서 발생하는 혼동은 학습된 특징 표현(Learned Feature Representation)에 더욱 광범위한 취약점(Broader Weakness)이 존재함을 나타낼 수 있다.

절제 연구(Ablation Study)는 개별 학습 기법(Training Technique)의 기여도(Contribution)를 결정하기 위한 체계적인 접근 방식(Systematic Approach)을 제공한다. 참조 구성(Reference Configuration)은 더욱 강력한 데이터 증강, 레이블 평활화, 대안적인 최적화 알고리즘(Alternative Optimizer), 서로 다른 학습률 스케줄(Learning Rate Schedule)을 통합한 변형 구성(Variant Configuration)과 비교할 수 있다. 일관된 데이터셋 분할(Dataset Partition), 평가 절차(Evaluation Procedure), 계산 자원 한도(Computational Budget)를 유지하면 실험 비교(Experimental Comparison)의 해석 가능성(Interpretability)을 향상시킬 수 있다.

계산 효율성(Computational Efficiency)은 고급 CIFAR-100 학습 과정 전반에서 중요한 고려 사항으로 유지되어야 한다. 매개변수 수(Parameter Count), 부동소수점 연산량(Floating-point Operations, FLOPs), 메모리 사용량(Memory Consumption), 학습 소요 시간(Training Duration), 추론 지연 시간(Inference Latency)은 분류 정확도 이외의 상호 보완적인 정보를 제공한다. 일관된 계산 제약 조건(Computational Constraint)에서 아키텍처를 비교하면 성능 개선(Performance Improvement)이 추가적인 자원 요구사항(Resource Requirement)을 정당화할 수 있는지를 판단하는 데 도움이 된다.

고급 CIFAR-100 학습(Advanced CIFAR-100 Training)은 궁극적으로 아키텍처 개선(Architectural Improvement), 정교한 데이터 증강(Sophisticated Augmentation), 정규화(Regularization), 최적화 전략(Optimization Strategy), 체계적인 평가(Systematic Evaluation)가 어떻게 하나의 통합된 분류 파이프라인(Unified Classification Pipeline)으로 결합될 수 있는지를 보여준다. 이러한 벤치마크를 통해 획득한 경험은 더욱 광범위한 범주 공간(Larger Category Space), 복잡한 시각적 분포(Complex Visual Distribution), 후속 ImageNet 방식의 분류 작업 흐름(ImageNet-style Classification Workflow)에 필요한 엔지니어링 요구사항(Engineering Requirement)을 처리하기 위한 실용적인 기반(Practical Foundation)을 확립한다.

## 09.03 ImageNet Style Training Workflow [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

ImageNet 방식의 학습(ImageNet-style Training)은 복잡한 환경 조건에서 다양한 시각적 범주를 인식할 수 있는 합성곱 신경망(Convolutional Neural Networks, CNNs)을 개발하기 위해 설계된 대규모 이미지 분류 작업 흐름(Large-scale Image Classification Workflow)을 의미한다. CIFAR-10 및 CIFAR-100 실험과 달리 ImageNet 방식의 학습은 훨씬 더 많은 계산 자원(Computational Resource), 정교한 데이터 처리 파이프라인(Data Processing Pipeline), 확장 가능한 최적화 전략(Scalable Optimization Strategy), 체계적인 성능 평가(Systematic Performance Evaluation)를 요구한다.

일반적으로 ImageNet-1K라고 불리는 ImageNet 대규모 시각 인식 챌린지(ImageNet Large Scale Visual Recognition Challenge) 분류 데이터셋은 1,000개의 객체 범주(Object Category)에 걸쳐 약 128만 개의 학습 이미지(Training Image)와 50,000개의 검증 이미지(Validation Image)를 포함한다. 이러한 이미지는 공간 해상도(Spatial Resolution), 객체 크기(Object Scale), 조명(Illumination), 시점(Viewpoint), 배경 복잡도(Background Complexity), 시각적 외관(Visual Appearance)에서 상당한 차이를 보이며, 표현 학습(Representation Learning)을 위한 도전적인 환경을 제공한다.

ImageNet 방식의 학습에서 주요 목표는 개별 학습 샘플을 넘어 일반화할 수 있는 시각적 표현(Visual Representation)을 개발하는 것이다. CNN은 이미지 구성(Image Composition)과 환경 조건(Environmental Condition)의 변화에 대한 강건성(Robustness)을 유지하면서 세부적인 의미론적 차이(Fine-grained Semantic Difference)를 구별해야 한다. 이렇게 사전 학습된 표현(Pretrained Representation)은 객체 탐지(Object Detection), 세그멘테이션(Segmentation), 산업 검사(Industrial Inspection) 및 기타 컴퓨터 비전 응용 분야(Computer Vision Application)에서도 전이 학습(Transfer Learning)을 지원할 수 있다.

데이터셋 구성(Dataset Organization)은 확장 가능한 분류 파이프라인(Scalable Classification Pipeline)의 기반을 확립한다. 이미지는 일반적으로 개별 의미론적 범주(Semantic Category)에 대응하는 하위 디렉터리를 포함하는 학습 및 검증 디렉터리로 구분된다. 각각의 범주에는 일관된 숫자형 클래스 인덱스(Numerical Class Index)가 할당된다. 학습을 시작하기 전에 데이터셋 무결성 검사(Dataset Integrity Check)를 통해 손상된 이미지, 누락된 파일, 잘못된 레이블, 범주 매핑(Category Mapping)의 불일치를 식별해야 한다.

이미지 전처리(Image Preprocessing)는 서로 다른 해상도와 종횡비(Aspect Ratio)를 가진 이미지를 표준화된 입력 텐서(Standardized Input Tensor)로 변환한다. 일반적인 ImageNet 학습 구성에서는 224×224 픽셀의 공간 해상도와 3개의 RGB 채널을 가진 이미지를 사용한다. 무작위 크기 조정 자르기(Random Resized Cropping)는 서로 다른 크기와 종횡비를 가진 이미지 영역을 추출한 후 필요한 입력 크기로 조정하여 객체 외관의 다양한 변화를 학습하도록 한다.

검증 전처리(Validation Preprocessing)는 일관된 성능 비교를 보장하기 위해 결정론적(Deterministic)으로 유지되어야 한다. 일반적으로 짧은 이미지 변의 길이를 256픽셀로 조정한 다음 중앙에서 224×224 픽셀 영역을 자르는 구성을 사용한다. 이후 픽셀값은 부동소수점 텐서(Floating-point Tensor)로 변환되고 문서화된 채널별 통계량(Channel-wise Statistics)을 사용하여 정규화된다. 대안적인 아키텍처는 서로 다른 입력 해상도 또는 전처리 구성을 요구할 수 있다.

데이터 증강(Data Augmentation)은 시각적 객체가 매우 다양한 조건에서 나타나기 때문에 대규모 분류에서 특히 중요하다. 무작위 수평 반전(Random Horizontal Flipping), 색상 변동(Color Jittering), 무작위 크기 조정 자르기(Random Resized Cropping), 제어된 기하학적 변환(Controlled Geometric Transformation)은 학습 데이터의 다양성을 증가시킨다. Mixup, CutMix, RandAugment, Random Erasing과 같은 고급 증강 기법(Advanced Augmentation Technique)은 적절하게 설정할 경우 일반화 성능을 더욱 향상시킬 수 있다.

데이터 로딩 파이프라인(Data Loading Pipeline)은 가속기 활용률(Accelerator Utilization)을 높게 유지할 수 있을 만큼 효율적으로 학습 샘플을 공급해야 한다. 병렬 이미지 디코딩(Parallel Image Decoding), 비동기 전처리(Asynchronous Preprocessing), 다중 데이터 로딩 작업자(Multiple Data Loading Worker), 고정된 호스트 메모리(Pinned Host Memory), 데이터 프리페칭(Data Prefetching)은 최적화 단계 사이에서 발생하는 지연을 줄일 수 있다. 스토리지 접근이나 CPU 전처리가 비효율적이면 강력한 GPU를 사용하더라도 심각한 병목 현상(Bottleneck)이 발생할 수 있다.

CNN 아키텍처 선택(CNN Architecture Selection)은 분류 목적(Classification Objective), 계산 자원(Computational Resource), 배포 요구사항(Deployment Requirement)에 따라 결정된다. ResNet은 널리 알려진 아키텍처 기준 모델(Architectural Baseline)을 제공하며, EfficientNet, ConvNeXt, RegNet, MobileNet은 예측 성능(Predictive Performance)과 계산 효율성(Computational Efficiency)의 균형을 확보하기 위한 대안적인 접근 방식을 제공한다. 아키텍처를 비교할 때는 입력 해상도, 매개변수 수(Parameter Count), 활성화 메모리(Activation Memory), 실제 하드웨어 실행 특성(Hardware Execution Characteristic)을 고려해야 한다.

합성곱 백본(Convolutional Backbone)은 입력 이미지를 점진적으로 계층적 특징 표현(Hierarchical Feature Representation)으로 변환한다. 초기 계층은 지역적인 시각 구조(Local Visual Structure)를 추출하는 반면, 심층 단계(Deep Stage)는 점점 더 넓은 수용 영역(Receptive Field)에 걸쳐 정보를 통합한다. 공간 다운샘플링(Spatial Downsampling)은 채널 용량(Channel Capacity)이 증가하는 과정에서 계산 요구사항을 감소시킨다. 전역 평균 풀링(Global Average Pooling)은 일반적으로 최종 공간 특징 맵(Spatial Feature Map)을 분류 헤드(Classification Head)에 전달하기 위한 간결한 표현으로 집계한다.

분류 헤드(Classification Head)는 사전에 정의된 ImageNet 범주에 대응하는 1,000개의 출력 로짓(Output Logit)을 생성한다. 교차 엔트로피 손실(Cross-entropy Loss)은 예측 클래스 분포(Predicted Class Distribution)와 실제 정답 레이블(Ground-truth Label) 사이의 차이를 측정함으로써 일반적인 지도학습 목적 함수(Supervised Learning Objective)를 제공한다. 레이블 평활화(Label Smoothing)는 목표 확률 질량(Target Probability Mass)의 일부를 정답이 아닌 범주에 분배하여 과도한 예측 신뢰도(Excessive Prediction Confidence)를 감소시킬 수 있다.

대규모 CNN 학습(Large-scale CNN Training)에서는 모멘텀을 적용한 확률적 경사 하강법(Stochastic Gradient Descent with Momentum)이나 AdamW와 같은 적응적 최적화 알고리즘(Adaptive Optimizer)을 자주 사용한다. 모멘텀을 적용한 SGD는 잔차 아키텍처(Residual Architecture)를 위한 전통적인 기준을 제공하며, AdamW는 적응적 매개변수 갱신(Adaptive Parameter Update)과 분리된 가중치 감쇠(Decoupled Weight Decay)를 제공한다. 최적화 알고리즘 선택은 아키텍처 특성, 학습 기간(Training Duration), 정규화 요구사항(Regularization Requirement), 의도된 학습률 스케줄(Learning Rate Schedule)을 고려해야 한다.

학습률 스케줄링(Learning Rate Scheduling)은 전체 학습 과정에서 최적화 동작(Optimization Behavior)을 조정한다. 초기의 높은 학습률은 매개변수 공간(Parameter Space)을 빠르게 탐색하도록 지원하며, 점진적인 학습률 감소는 더욱 정교한 수렴(Convergence)을 가능하게 한다. 다단계 감쇠(Multi-step Decay)와 코사인 어닐링(Cosine Annealing)은 일반적으로 사용되는 전략이다. 학습률 웜업(Learning Rate Warmup)은 특히 큰 유효 배치 크기(Effective Batch Size)를 사용할 때 초기 학습 안정성을 향상시킬 수 있다.

배치 크기(Batch Size)는 기울기 추정(Gradient Estimation), 메모리 사용량(Memory Consumption), 계산 처리량(Computational Throughput), 최적화 동작에 직접적인 영향을 미친다. 더 큰 배치는 가속기 활용률을 향상시킬 수 있지만 학습률과 정규화 설정을 조정해야 할 수 있다. 선형 학습률 스케일링(Linear Learning Rate Scaling)은 특정 SGD 구성에서 유용한 초기 경험적 기준(Heuristic)을 제공하지만, 모든 아키텍처와 최적화 알고리즘에서 효과가 보장되는 것은 아니다.

예시적인 ImageNet 학습 구성(Illustrative ImageNet Training Configuration)은 ResNet-50, 256의 유효 배치 크기, 0.9의 모멘텀을 적용한 SGD, 0.1의 초기 학습률, 0.0001의 가중치 감쇠를 사용할 수 있다. 전통적인 학습 스케줄은 90 에포크에 걸쳐 진행될 수 있으며, 현대적인 구성에서는 더 긴 학습 기간과 강력한 데이터 증강을 사용하는 경우가 많다. 이러한 설정은 보편적으로 최적화된 매개변수가 아니라 참조 구성을 나타낸다.

분산 학습(Distributed Training)은 여러 가속기에서 대규모 이미지 분류 작업을 처리할 수 있도록 한다. 분산 데이터 병렬 학습(Distributed Data Parallel Training)은 참여하는 각 GPU에 모델 복제본(Model Replica)을 유지하고 서로 다른 미니배치(Mini-batch)를 각각의 복제본에 분배한다. 매개변수 갱신 이전에 장치 간 기울기가 동기화되므로 유효 배치 크기를 증가시키면서 개별 가속기에 할당되는 계산 작업량을 줄일 수 있다.

분산 데이터 샘플링(Distributed Data Sampling)은 학습 샘플이 참여 프로세스(Participating Process) 전체에 적절하게 분할되도록 해야 한다. 균형 잡힌 작업량을 유지하기 위해 필요한 패딩(Padding)을 제외하면 각 프로세스는 서로 다른 데이터셋 영역을 전달받아야 한다. 에포크 사이에는 학습 다양성(Training Diversity)을 유지하도록 무작위 섞기(Random Shuffling)를 조정해야 한다. 잘못된 샘플링 구성은 불필요한 데이터 중복, 불완전한 데이터셋 활용, 일관되지 않은 실험 결과를 발생시킬 수 있다.

혼합 정밀도 학습(Mixed-precision Training)은 필요한 경우 FP16 또는 BF16 수치 형식(Numerical Format)을 사용하여 적절한 연산을 수행하면서 더 높은 정밀도가 필요한 부분은 높은 정밀도로 유지한다. 최신 가속기는 낮은 정밀도의 행렬 연산(Lower-precision Matrix Operation)을 훨씬 높은 처리량으로 수행할 수 있다. 자동 혼합 정밀도(Automatic Mixed Precision)와 필요한 경우의 기울기 스케일링(Gradient Scaling)은 메모리 사용량을 줄이면서 수치적 안정성(Numerical Stability)을 유지하는 데 도움이 된다.

학습 루프(Training Loop)는 이미지 로딩(Image Loading), 순전파(Forward Propagation), 손실 계산(Loss Computation), 역전파(Backpropagation), 기울기 동기화(Gradient Synchronization), 최적화 알고리즘 갱신(Optimizer Update)을 통합한다. 각각의 반복 과정(Iteration)은 미니배치를 처리하고 학습 가능한 신경망 매개변수(Trainable Network Parameter)를 수정한다. 학습률 스케줄러(Learning Rate Scheduler)는 의도된 반복 기반 또는 에포크 기반 설정에 따라 갱신된다. 불필요한 동기화나 계산 오버헤드(Computational Overhead)를 유발하지 않으면서 학습 통계량(Training Statistics)을 수집해야 한다.

정규화 기법(Regularization Technique)은 개별 학습 샘플에 대한 과도한 의존성을 방지하고 일반화 성능을 향상시키는 데 도움이 된다. 가중치 감쇠(Weight Decay), 레이블 평활화(Label Smoothing), 드롭아웃(Dropout), 확률적 깊이(Stochastic Depth), 고급 데이터 증강(Advanced Data Augmentation)은 상호 보완적인 정규화 메커니즘(Regularization Mechanism)을 제공한다. 과도한 정규화는 특히 최적화 초기 단계에서 유용한 특징 학습(Feature Learning)을 억제할 수 있으므로 이들의 결합 강도를 신중하게 조정해야 한다.

모델 체크포인트 관리(Model Checkpointing)는 ImageNet 방식의 학습에 상당한 계산 시간이 필요할 수 있기 때문에 필수적이다. 체크포인트에는 모델 매개변수(Model Parameter), 최적화 알고리즘 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State), 해당하는 경우 혼합 정밀도 스케일러 상태(Mixed-precision Scaler State), 에포크 정보를 보존해야 한다. 난수 생성기 상태(Random Number Generator State)와 구성 메타데이터(Configuration Metadata)를 추가로 저장하면 학습 중단이나 하드웨어 장애 이후에도 재현 가능한 학습 재개(Reproducible Training Resumption)를 지원할 수 있다.

검증(Validation)은 일반적으로 각 학습 에포크가 종료된 이후 또는 사전에 정의된 간격(Predefined Interval)에 따라 독립적인 검증 데이터셋을 사용하여 수행된다. 모델은 평가 모드(Evaluation Mode)로 동작해야 하며, 기울기 계산을 비활성화하고 정규화 계층(Normalization Layer)은 저장된 통계량을 사용해야 한다. 분산 환경에서는 분산 샘플링 과정에서 중복된 샘플이 도입될 수 있다는 점을 고려하면서 프로세스 전체의 평가 결과를 정확하게 집계해야 한다.

Top-1 정확도(Top-1 Accuracy)는 가장 높은 점수를 가진 예측 범주가 실제 정답 레이블과 일치하는 이미지의 비율을 측정한다. Top-5 정확도(Top-5 Accuracy)는 실제 정답 범주가 가장 높은 점수를 가진 다섯 개의 예측 범주에 포함되는지를 측정한다. 이러한 상호 보완적인 평가 지표(Complementary Metric)는 많은 범주가 미세한 시각적 차이(Fine-grained Visual Difference)와 중첩되는 의미론적 특성(Overlapping Semantic Characteristic)을 가지는 ImageNet 분류에서 특히 유용하다.

학습 진단(Training Diagnostics)은 분류 정확도와 손실값을 넘어 확장되어야 한다. 학습률 변화, 기울기 노름(Gradient Norm), 가속기 활용률(Accelerator Utilization), 메모리 사용량, 데이터 로딩 시간(Data Loading Time), 이미지 처리 처리량(Image Processing Throughput)은 최적화와 시스템 동작(System Behavior)에 관한 유용한 정보를 제공한다. 이러한 지표를 모니터링하면 수치적 불안정성(Numerical Instability), 계산 병목 현상(Computational Bottleneck), 비효율적인 자원 할당(Inefficient Resource Allocation), 예상하지 못한 학습 실패(Unexpected Training Failure)를 식별할 수 있다.

오류 분석(Error Analysis)은 잘못 분류된 이미지의 시각적 및 의미론적 특성을 조사한다. 세부 범주(Fine-grained Category)는 유사한 객체 구조(Object Structure), 질감(Texture), 맥락적 관계(Contextual Relationship)로 인해 혼동될 수 있다. 추가적인 오류는 가림(Occlusion), 비정상적인 시점(Unusual Viewpoint), 모호한 주석(Ambiguous Annotation), 배경 의존성(Background Dependence)에서 발생할 수 있다. 클래스별 평가 지표(Per-class Metric)와 혼동 분석(Confusion Analysis)은 데이터셋 품질과 특징 추출을 개선하기 위한 방향을 제시할 수 있다.

실험 재현성(Experimental Reproducibility)을 확보하려면 데이터셋 버전(Dataset Version), 아키텍처 구성(Architecture Configuration), 전처리 연산(Preprocessing Operation), 데이터 증강 정책(Augmentation Policy), 최적화 알고리즘 설정(Optimizer Setting), 학습률 스케줄, 무작위 시드(Random Seed), 소프트웨어 환경(Software Environment)을 문서화해야 한다. 하드웨어 구성과 분산 학습 매개변수(Distributed Training Parameter)도 기록해야 한다. 독립적으로 학습된 모델이나 공개된 벤치마크 결과(Published Benchmark Result)를 비교할 때는 일관된 평가 프로토콜(Evaluation Protocol)이 필요하다.

계산 효율성(Computational Efficiency)은 예측 성능과 함께 평가되어야 한다. 매개변수 수(Parameter Count), 부동소수점 연산량(Floating-point Operations), 학습 소요 시간(Training Duration), 최대 메모리 사용량(Peak Memory Consumption), 에너지 소비량(Energy Consumption), 추론 지연 시간(Inference Latency)은 분류 모델의 실질적인 비용을 나타낸다. 특히 학습된 백본을 자원 제약 환경(Resource-constrained Environment)에 배포할 경우 분류 정확도의 향상이 훨씬 더 큰 계산 요구사항을 정당화하는 것은 아닐 수 있다.

ImageNet으로 사전 학습된 CNN(ImageNet-pretrained CNN)은 후속 컴퓨터 비전 작업(Downstream Computer Vision Task)을 위한 가치 있는 출발점을 제공한다. 학습된 백본은 고정된 특징 추출기(Fixed Feature Extractor)로 유지하거나 도메인 특화 데이터셋(Domain-specific Dataset)을 사용하여 미세 조정(Fine-tuning)할 수 있다. 기존의 1,000개 클래스 분류 헤드를 교체하면 새로운 범주 구조(Category Structure)에 맞게 모델을 조정할 수 있다. 전이 학습은 대규모 지도학습을 통해 획득한 유용한 시각적 표현을 보존하면서 학습 요구사항을 줄일 수 있다.

ImageNet 방식의 학습 작업 흐름(ImageNet-style Training Workflow)은 궁극적으로 대규모 데이터셋 관리(Large-scale Dataset Management), 계층적 특징 추출(Hierarchical Feature Extraction), 고급 데이터 증강(Advanced Data Augmentation), 분산 최적화(Distributed Optimization), 혼합 정밀도 계산(Mixed-precision Computation), 체크포인트 관리(Checkpoint Management), 체계적인 평가(Systematic Evaluation)를 통합한다. 이러한 규모에서 신뢰할 수 있는 작업 흐름을 구축하는 것은 현대적인 CNN 아키텍처(Modern CNN Architecture)를 개발하고 분류 능력을 전문적인 산업 및 실제 환경의 컴퓨터 비전 시스템(Real-world Computer Vision System)으로 확장하기 위한 엔지니어링 기반(Engineering Foundation)을 확립한다.

## 09.04 Multi Class Classification [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

다중 클래스 분류(Multi-class Classification)는 컴퓨터 비전(Computer Vision)에서 합성곱 신경망(Convolutional Neural Networks, CNNs)의 기본적인 응용 분야 중 하나이다. 다중 클래스 분류는 여러 개의 사전 정의된 클래스(Predefined Class) 중에서 입력 이미지를 정확히 하나의 범주에 할당할 수 있도록 한다. 두 개의 범주를 구분하는 이진 분류(Binary Classification)와 달리, 다중 클래스 분류는 하나의 공유된 특징 공간(Feature Space) 안에서 여러 개의 잠재적으로 유사한 시각적 범주를 구분하는 결정 경계(Decision Boundary)를 학습해야 한다.

이미지 분류 시스템(Image Classification System)에서 각각의 입력 이미지는 공간 및 색상 정보를 포함하는 수치 텐서(Numerical Tensor)로 표현된다. CNN은 연속적인 합성곱 계층(Convolutional Layer)을 통해 이 텐서를 처리하여 점점 더 추상화된 시각적 특징(Visual Feature)을 추출한다. 최종 분류 계층(Final Classification Layer)은 학습된 표현을 클래스별 예측 점수(Class-specific Prediction Score)로 변환하여 모델이 입력 이미지를 가장 잘 설명하는 범주를 결정할 수 있도록 한다.

다중 클래스 분류 문제(Multi-class Classification Problem)는 명확하게 정의된 상호 배타적 범주(Mutually Exclusive Category) 집합에서 시작된다. 각각의 학습 이미지(Training Image)는 올바른 의미론적 클래스(Semantic Class)를 나타내는 하나의 정답 레이블(Ground-truth Label)과 연결된다. 예를 들어, 산업 검사 시스템(Industrial Inspection System)은 제조 부품(Manufactured Component)을 정상(Normal), 긁힘(Scratched), 균열(Cracked), 변형(Deformed), 오염(Contaminated)으로 분류할 수 있다. 모델은 수작업으로 지정된 분류 규칙(Manually Specified Classification Rule)에 의존하지 않고 시각적 증거(Visual Evidence)를 통해 이러한 범주를 구별하는 방법을 학습해야 한다.

클래스의 수와 특성은 분류 난이도(Classification Difficulty)에 큰 영향을 미친다. 형태(Shape), 색상(Color), 질감(Texture)이 뚜렷하게 다른 범주는 상대적으로 쉽게 분리할 수 있지만, 시각적으로 유사한 범주는 더욱 판별적인 특징 표현(Discriminative Feature Representation)을 요구한다. 따라서 분류 데이터셋(Classification Dataset)은 신뢰할 수 있는 학습을 지원하기 위해 서로 다른 외관(Appearance), 방향(Orientation), 조명 조건(Illumination Condition), 객체 크기(Object Scale), 배경 변화(Background Variation)에 대한 충분한 샘플을 포함해야 한다.

데이터셋 구성(Dataset Organization)은 다중 클래스 분류 파이프라인(Multi-class Classification Pipeline)의 중요한 부분이다. 각각의 이미지는 올바른 범주에 할당되어야 하며, 클래스 레이블은 일관된 방식으로 숫자 인덱스(Numerical Index)에 매핑되어야 한다. 디렉터리 기반 데이터셋(Directory-based Dataset)은 일반적으로 각 클래스에 하나의 하위 디렉터리를 사용하므로 데이터 로딩 프레임워크(Data Loading Framework)가 레이블을 자동으로 추론할 수 있다. 범주 이름과 숫자 인덱스 사이의 매핑은 학습, 검증, 추론 전 과정에서 변경되지 않아야 한다.

데이터셋은 학습(Training), 검증(Validation), 테스트(Test) 하위 집합으로 분할해야 한다. 학습 샘플은 모델 매개변수(Model Parameter)를 최적화하는 데 사용되며, 검증 샘플은 모델 선택(Model Selection)과 하이퍼파라미터 조정(Hyperparameter Tuning)을 지원한다. 테스트 샘플은 최종 일반화 성능(Final Generalization Performance)을 독립적으로 추정하는 데 사용된다. 계층적 분할(Stratified Splitting)은 각 하위 집합에서 범주별 상대적 빈도를 유지하여 특정 클래스가 검증이나 테스트 과정에서 충분히 포함되지 않는 상황을 줄이는 데 도움이 된다.

이미지 전처리(Image Preprocessing)는 입력 이미지를 일관된 텐서 표현(Tensor Representation)으로 변환한다. 이미지마다 공간 해상도(Spatial Resolution), 색상 특성(Color Characteristic), 파일 형식(File Format)이 다를 수 있으므로 일반적으로 디코딩(Decoding)과 크기 조정(Resizing) 연산이 필요하다. RGB 채널 변환(RGB Channel Conversion), 부동소수점 변환(Floating-point Transformation), 정규화(Normalization)는 표준화된 수치 입력(Standardized Numerical Input)을 제공한다. 모델 학습과 배포 사이의 데이터 분포 불일치(Distribution Inconsistency)를 방지하기 위해 핵심적인 전처리 구성은 일관되게 유지되어야 한다.

이미지 크기 조정(Image Resizing)은 분류 작업의 시각적 특성을 고려해야 한다. 과도한 다운샘플링(Downsampling)은 관련 범주를 구분하는 작은 결함, 미세한 질감(Fine Texture), 미묘한 구조적 차이(Subtle Structural Difference)를 제거할 수 있다. 반대로 불필요하게 높은 해상도는 계산 비용(Computational Cost)과 메모리 사용량(Memory Consumption)을 증가시킨다. 선택된 입력 해상도는 가용 하드웨어와 추론 요구사항(Inference Requirement)을 충족하면서 분류에 필요한 시각 정보를 보존해야 한다.

데이터 증강(Data Augmentation)은 동일한 학습 이미지의 다양한 형태를 CNN에 제공함으로써 강건성(Robustness)을 향상시킨다. 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 회전(Rotation), 색상 조정(Color Adjustment) 및 기타 기하학적 변환(Geometric Transformation)은 실제 환경에서 발생하는 다양한 변화를 모방할 수 있다. 그러나 데이터 증강 연산은 원본 이미지의 의미론적 정체성(Semantic Identity)을 보존해야 한다. 클래스의 정의적 특성(Defining Characteristic)을 변경하는 변환은 잘못된 학습 신호(Training Signal)를 유발할 수 있다.

CNN은 합성곱 연산(Convolution Operation), 비선형 활성화 함수(Nonlinear Activation Function), 정규화 계층(Normalization Layer), 공간 다운샘플링(Spatial Downsampling)을 통해 계층적 표현(Hierarchical Representation)을 추출한다. 초기 계층(Early Layer)은 일반적으로 경계(Edge), 기울기(Gradient), 색상 전이(Color Transition), 지역적 질감(Local Texture)을 포착한다. 중간 계층(Intermediate Layer)은 이러한 저수준 특성을 더욱 복잡한 구조로 결합하며, 심층 계층(Deep Layer)은 의미론적 범주를 구별하는 패턴을 학습한다. 이러한 계층적 특징 추출(Hierarchical Feature Extraction)을 통해 신경망은 수작업으로 설계된 시각적 특징 설명자(Visual Feature Descriptor) 없이도 분류를 수행할 수 있다.

백본(Backbone)은 분류 시스템의 표현 능력(Representational Capacity)을 결정한다. ResNet, EfficientNet, MobileNet, ConvNeXt, RegNet과 같은 아키텍처는 특징 품질(Feature Quality), 계산 복잡도(Computational Complexity), 모델 크기(Model Size), 추론 지연 시간(Inference Latency) 사이에서 서로 다른 균형을 제공한다. 시각적으로 구별되는 범주가 제한적인 경우 비교적 작은 아키텍처로 충분할 수 있지만, 더욱 복잡한 분류 작업에서는 심층 신경망(Deeper Network)이나 성능이 향상된 사전 학습 백본(Pretrained Backbone)이 유리할 수 있다.

분류 헤드(Classification Head)는 백본이 생성한 특징 표현(Feature Representation)을 클래스별 로짓 벡터(Class-specific Logit Vector)로 변환한다. 데이터셋이 상호 배타적인 K개의 범주를 포함한다면, 최종 완전 연결 계층(Fully Connected Layer)은 각각의 입력 이미지에 대해 K개의 출력값을 생성한다. 각각의 로짓(Logit)은 특정 범주에 대한 모델의 정규화되지 않은 선호도(Unnormalized Preference)를 나타낸다. 가장 높은 예측 점수(Prediction Score)를 가진 범주가 최종 분류 결과로 선택된다.

소프트맥스 함수(Softmax Function)는 출력 로짓을 정규화된 확률 분포(Normalized Probability Distribution)로 변환한다. 각각의 로짓에 지수 변환(Exponential Transformation)을 적용한 다음 모든 클래스의 지수값 합으로 나눈다. 따라서 모든 예측 확률(Predicted Probability)은 0과 1 사이의 값을 가지며, 전체 범주에 대한 확률의 합은 1이 된다. 이를 통해 모델이 각 클래스에 대해 가지는 상대적인 선호도를 해석할 수 있다.

다중 클래스 문제(Multi-class Problem)에서 예측 클래스(Predicted Class)는 일반적으로 가장 높은 확률을 기준으로 결정된다. 그러나 가장 높은 확률을 반드시 신뢰할 수 있는 확신의 척도(Reliable Measure of Certainty)로 해석해서는 안 된다. 신경망은 입력이 익숙하지 않거나 모호한 경우에도 높은 신뢰도를 가진 예측을 생성할 수 있다. 따라서 분류 결정이 운영상 중요한 결과를 초래하는 경우 확률 보정(Probability Calibration)과 불확실성 분석(Uncertainty Analysis)을 통해 추가적인 정보를 확보할 수 있다.

범주형 교차 엔트로피(Categorical Cross-entropy)는 상호 배타적인 다중 클래스 분류(Mutually Exclusive Multi-class Classification)를 위한 표준 손실 함수(Standard Loss Function)이다. 이 함수는 정답 범주에 할당된 예측 확률의 음의 로그값(Negative Logarithm)을 측정한다. 모델이 실제 정답 클래스(Ground-truth Class)에 높은 확률을 할당하면 손실은 작아진다. 반대로 정답 클래스에 대한 예측 확률이 낮으면 손실이 증가하며, 기울기 기반 최적화(Gradient-based Optimization)를 통해 신경망의 매개변수를 수정하도록 유도한다.

학습 과정(Training Process)은 반복적인 순전파(Forward Pass)와 역전파(Backward Pass)로 구성된다. 순전파 과정에서 이미지 미니배치(Image Mini-batch)가 CNN을 통과하여 클래스 로짓(Class Logit)을 생성한다. 손실 함수는 이러한 예측과 정답 레이블을 비교한다. 역전파는 학습 가능한 매개변수(Trainable Parameter)에 대한 기울기를 계산하고, 최적화 알고리즘(Optimizer)은 연속적인 반복 과정을 통해 분류 손실(Classification Loss)을 감소시키도록 신경망을 갱신한다.

모멘텀을 적용한 확률적 경사 하강법(Stochastic Gradient Descent with Momentum)과 AdamW는 다중 클래스 CNN 학습에 일반적으로 사용되는 최적화 알고리즘이다. 학습률(Learning Rate)은 매개변수 갱신의 크기를 결정하며, 모멘텀(Momentum)이나 적응적 기울기 추정(Adaptive Gradient Estimation)은 최적화 경로(Optimization Trajectory)에 영향을 미친다. 가중치 감쇠(Weight Decay)는 과도한 매개변수 증가를 억제하고 과적합(Overfitting)을 제어하는 데 도움이 된다. 최적화 알고리즘과 하이퍼파라미터(Hyperparameter)는 모델 아키텍처, 데이터셋 복잡도, 배치 크기(Batch Size), 학습 동작(Training Behavior)에 따라 선택해야 한다.

학습률 스케줄링(Learning Rate Scheduling)은 학습 전반에 걸쳐 학습률을 조정함으로써 최적화를 향상시킨다. 상대적으로 높은 초기 학습률은 초기 학습을 가속할 수 있으며, 점진적인 감소는 더욱 정교한 수렴(Convergence)을 지원한다. 코사인 어닐링(Cosine Annealing), 다단계 감쇠(Multi-step Decay), 웜업 전략(Warmup Strategy)은 분류 실험에서 자주 사용된다. 이러한 스케줄의 효과는 학습 손실에만 의존하지 않고 검증 성능(Validation Performance)을 기준으로 평가해야 한다.

클래스 불균형(Class Imbalance)은 다중 클래스 분류에 상당한 영향을 미칠 수 있다. 특정 범주가 다른 범주보다 훨씬 많은 학습 샘플을 포함하면 모델은 빈번하게 등장하는 클래스에 편향될 수 있다. 소수 클래스(Minority Class)를 제대로 인식하지 못하더라도 전체 정확도(Overall Accuracy)는 높게 유지될 수 있다. 클래스 가중 교차 엔트로피(Class-weighted Cross-entropy), 균형 샘플링(Balanced Sampling), 오버샘플링(Oversampling), 신중하게 설계된 데이터 증강은 이러한 문제를 줄일 수 있지만, 그 효과는 원래 데이터 분포(Original Data Distribution)를 기준으로 평가해야 한다.

레이블 평활화(Label Smoothing)는 또 다른 유용한 정규화 기법(Regularization Technique)이다. 목표 확률 전체를 하나의 클래스에 할당하는 대신, 확률 질량(Probability Mass)의 일부를 나머지 범주에 분배한다. 이는 지나치게 확신에 찬 예측(Excessively Confident Prediction)을 억제하고 일반화 성능을 향상시킬 수 있다. 그러나 평활화 강도(Smoothing Strength)가 지나치게 높으면 서로 밀접하게 관련된 범주를 구별하는 모델의 능력이 저하될 수 있으므로 신중하게 선택해야 한다.

검증 과정(Validation Process)에서 모델은 평가 모드(Evaluation Mode)로 동작하며 기울기 계산(Gradient Computation)은 비활성화된다. 배치 정규화(Batch Normalization)는 저장된 이동 통계량(Stored Running Statistics)을 사용하고 드롭아웃(Dropout)은 비활성화된다. 검증 손실(Validation Loss)과 정확도(Accuracy)는 매개변수 최적화에 사용되지 않은 샘플을 통해 계산된다. 에포크(Epoch)별로 이러한 지표를 모니터링하면 과적합, 과소적합(Underfitting), 불안정한 최적화, 부적절한 학습 구성을 식별하는 데 도움이 된다.

정확도(Accuracy)는 올바르게 분류된 이미지의 비율을 측정하는 직관적인 지표를 제공한다. 그러나 클래스별 동작(Class-specific Behavior)을 이해하려면 추가적인 평가 지표가 필요하다. 정밀도(Precision)는 특정 범주로 예측된 결과 중 실제로 올바른 예측의 비율을 측정하며, 재현율(Recall)은 해당 범주의 실제 샘플 중 성공적으로 식별된 비율을 측정한다. F1 점수(F1-score)는 정밀도와 재현율의 조화평균(Harmonic Mean)을 통해 두 가지 오류 유형이 모두 중요한 상황에서 유용한 종합 지표를 제공한다.

매크로 평균 정밀도(Macro-averaged Precision), 재현율, F1 점수는 샘플 빈도와 관계없이 모든 범주에 동일한 중요도를 부여한다. 마이크로 평균 지표(Micro-averaged Metric)는 해당 점수를 계산하기 전에 모든 범주의 분류 결과를 통합한다. 가중 평균(Weighted Average)은 범주별 빈도를 반영한다. 이러한 평가 방법은 서로 보완적인 관점을 제공하며, 데이터셋에 불균등한 클래스 분포가 존재할 때 특히 유용하다.

혼동 행렬(Confusion Matrix)은 다중 클래스 분류 성능을 분석하기 위한 중요한 도구이다. 일반적으로 행(Row)은 실제 범주(Actual Category)를 나타내고 열(Column)은 예측 범주(Predicted Category)를 나타낸다. 올바른 예측은 대각선에 표시되며, 대각선 이외의 값은 분류 오류(Classification Error)를 나타낸다. 이러한 관계를 조사하면 어떤 범주가 자주 혼동되는지, 특정 시각적 유사성이 체계적인 인식 실패(Systematic Recognition Failure)에 영향을 미치는지를 확인할 수 있다.

Top-1 정확도(Top-1 Accuracy)는 가장 높은 점수를 가진 예측 범주가 정답 레이블과 일치하는지를 측정한다. Top-5 정확도(Top-5 Accuracy)는 정답 범주가 가장 높은 점수를 가진 다섯 개의 예측 결과에 포함되는지를 측정한다. Top-5 정확도는 대규모 ImageNet 평가에서 특히 일반적으로 사용되지만, 시각적으로 유사한 범주가 많은 분류 시스템에서도 유용한 정보를 제공할 수 있다.

오류 분석(Error Analysis)은 전체 평가 지표에만 의존하지 않고 잘못 분류된 이미지를 조사해야 한다. 오분류(Misclassification)는 낮은 이미지 품질(Image Quality), 모호한 시각적 특성(Ambiguous Visual Characteristic), 불완전한 주석(Incomplete Annotation), 배경 간섭(Background Interference), 가림(Occlusion), 불충분한 학습 샘플에서 발생할 수 있다. 이러한 사례를 조사하면 데이터 수집(Data Collection), 주석 품질(Annotation Quality), 전처리, 데이터 증강, 모델 아키텍처, 최적화 중 어느 부분을 개선해야 하는지 파악할 수 있다.

Grad-CAM과 관련된 해석 가능성 기법(Interpretability Technique)은 분류 결정에 영향을 미치는 이미지 영역(Image Region)을 식별하는 데 도움을 줄 수 있다. 이러한 방법은 CNN이 사용하는 특징에 대한 시각적 증거(Visual Evidence)를 제공하므로, 엔지니어는 예측이 의미 있는 객체 특성에 기반하는지 아니면 관련 없는 배경 패턴에 의존하는지를 조사할 수 있다. 이러한 분석은 잘못된 판단이 심각한 결과를 초래할 수 있는 산업 검사 및 안전 관련 분류 시스템에서 특히 중요하다.

체크포인트 관리(Checkpoint Management)는 학습의 중요한 단계에서 모델 매개변수를 보존한다. 일반적으로 검증 정확도 또는 검증 손실을 기준으로 가장 우수한 성능을 보이는 체크포인트(Best-performing Checkpoint)를 선택하며, 최종 체크포인트(Final Checkpoint)는 마지막 학습 상태를 나타낸다. 최적화 알고리즘 상태, 스케줄러 구성(Scheduler Configuration), 에포크 정보, 전처리 설정(Preprocessing Setting)을 저장하면 재현성(Reproducibility)을 향상시키고 신뢰할 수 있는 모델 복원(Model Restoration)을 지원할 수 있다.

추론(Inference)은 학습된 CNN을 이전에 관찰하지 않은 이미지에 적용하는 과정이다. 입력 이미지는 학습 과정에서 사용된 것과 동일한 핵심 전처리 연산을 거쳐야 하며, 학습에만 사용되는 무작위 데이터 증강은 제외해야 한다. 모델은 클래스 로짓을 생성하고, 이를 소프트맥스 함수를 통해 확률로 변환할 수 있다. 최종 출력에는 예측 범주, 해당 확률, 응용 프로그램(Application)에 필요한 추가 정보가 포함될 수 있다.

실제 운영 환경(Production Environment)에서 다중 클래스 분류는 추론 지연 시간, 처리량(Throughput), 메모리 사용량, 운영 신뢰성(Operational Reliability)도 고려해야 한다. 오프라인 평가(Offline Evaluation)에서 우수한 성능을 보이는 모델이라도 실시간 처리 요구사항(Real-time Processing Requirement)을 충족하지 못하면 적합하지 않을 수 있다. 혼합 정밀도 추론(Mixed-precision Inference), 양자화(Quantization), 가지치기(Pruning), 하드웨어별 가속(Hardware-specific Acceleration)과 같은 모델 최적화 기법(Model Optimization Technique)은 허용 가능한 분류 성능을 유지하면서 배포 비용(Deployment Cost)을 줄이는 데 도움이 된다.

다중 클래스 분류는 산업 비전(Industrial Vision), 로보틱스(Robotics), 자율 시스템(Autonomous System), 의료 영상(Medical Imaging), 범용 이미지 인식(General-purpose Image Recognition)을 위한 기본적인 기능을 제공한다. 잘 설계된 CNN 분류 파이프라인은 데이터셋 관리(Dataset Management), 전처리, 특징 추출(Feature Extraction), 분류 목적 함수(Classification Objective), 최적화, 평가, 배포를 통합한다. 이러한 구성 요소를 체계적으로 확립하면 신뢰할 수 있는 범주 인식(Category Recognition)이 가능해지며, 더욱 발전된 다중 레이블 분류(Multi-label Classification)와 특화된 시각 인식 시스템(Specialized Visual Recognition System)을 개발하기 위한 기반을 제공한다.

## 09.05 Multi Label Classification [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

다중 레이블 분류(Multi-label Classification)는 하나의 입력 이미지에 여러 개의 의미론적 범주(Semantic Category)를 동시에 연결할 수 있는 이미지 분류(Image Classification)의 중요한 확장 방식이다. 각각의 이미지가 상호 배타적인 범주(Mutually Exclusive Category) 중 정확히 하나에 속한다고 가정하는 다중 클래스 분류(Multi-class Classification)와 달리, 다중 레이블 분류에서는 여러 레이블을 동시에 활성화할 수 있다. 이러한 기능은 하나의 이미지에 여러 객체, 속성, 상태가 함께 존재하는 실제 시각 인식 작업(Visual Recognition Task)에서 필수적이다.

일반적인 다중 클래스 분류에서 모델은 사전에 정의된 여러 범주 중 하나를 선택한다. 다중 레이블 분류에서는 각 범주의 존재 여부를 독립적으로 추정한다. 예를 들어, 야외 이미지는 사람(Person), 자전거(Bicycle), 차량(Vehicle), 나무(Tree), 건물(Building)을 동시에 포함할 수 있다. 다중 레이블 CNN은 가장 높은 예측 점수를 가진 하나의 범주만 선택하는 것이 아니라 관련된 모든 범주를 인식해야 한다.

다중 레이블 분류의 수학적 표현(Mathematical Formulation)은 상호 배타적 분류(Mutually Exclusive Classification)와 다르다. K개의 사전 정의된 범주 집합이 주어졌을 때, 각 입력 이미지의 목표값(Target)은 K개의 요소를 가진 이진 벡터(Binary Vector)로 표현된다. 각 요소는 해당 범주가 존재하는지 또는 존재하지 않는지를 나타낸다. 정확히 하나의 양성 요소(Positive Element)를 포함하는 원-핫 인코딩(One-hot Encoding)과 달리, 다중 레이블 목표 벡터(Multi-label Target Vector)는 응용 환경에서 빈 레이블 집합(Empty Label Set)을 허용하는 경우를 포함하여 임의의 수의 양성 요소를 가질 수 있다.

따라서 다중 레이블 데이터셋(Multi-label Dataset)은 개별 범주 수준(Individual Category Level)의 주석을 필요로 한다. 각각의 이미지는 관련된 모든 시각적 개념(Visual Concept)을 설명하는 이진 레이블 집합(Binary Label Set)과 연결된다. 주석 품질(Annotation Quality)은 특히 중요한데, 누락된 레이블은 실제로 존재하는 객체나 속성을 존재하지 않는 것으로 모델에 잘못 학습시킬 수 있기 때문이다. 불완전한 주석(Incomplete Annotation)은 체계적인 거짓 음성 학습 신호(Systematic False-negative Learning Signal)를 유발하여 결과 분류기의 신뢰성을 감소시킬 수 있다.

데이터셋 구축(Dataset Construction)에서는 개별 레이블의 출현 빈도와 동시 출현 패턴(Co-occurrence Pattern)을 고려해야 한다. 특정 범주는 자주 나타날 수 있지만, 다른 범주는 이미지의 매우 적은 비율에서만 나타날 수 있다. 일부 레이블은 강한 통계적 관계(Statistical Relationship)를 가질 수도 있다. 예를 들어, 도로(Road)가 존재하면 차량(Vehicle)이 함께 나타나는 경우가 많으며, 하늘(Sky)은 건물(Building)이나 나무(Tree)와 함께 나타날 수 있다. 이러한 관계를 이해하면 클래스 불균형(Class Imbalance)과 잠재적인 레이블 간 의존성(Label Dependency)을 식별하는 데 도움이 된다.

정보 누출(Information Leakage)을 방지하기 위해 학습(Training), 검증(Validation), 테스트(Test) 데이터셋을 신중하게 분리해야 한다. 동일한 비디오, 물리적 환경, 촬영 세션(Capture Session)에서 생성된 이미지 사이에 강한 유사성이 존재한다면 가급적 동일한 하위 집합에 포함해야 한다. 그렇지 않으면 모델은 일반화할 수 있는 의미론적 특징(Semantic Feature)을 학습하는 대신 공유된 배경 특성(Shared Background Characteristic)을 활용할 수 있다. 다중 레이블 데이터셋 분할에서는 개별 레이블과 중요한 레이블 조합의 분포도 고려해야 한다.

이미지 전처리 파이프라인(Image Preprocessing Pipeline)은 일반적인 CNN 분류와 동일한 기본 원리를 따른다. 이미지를 디코딩하고, 크기를 조정하며, RGB 텐서(RGB Tensor)로 변환하고, 문서화된 채널별 통계량(Channel Statistics)을 사용하여 정규화한다. 입력 해상도(Input Resolution)는 작은 객체와 미세한 속성을 식별하는 데 필요한 시각적 세부 정보를 보존해야 한다. 학습, 검증, 추론 과정에서 일관된 전처리를 적용하는 것은 신뢰할 수 있는 예측 동작(Prediction Behavior)을 유지하는 데 필요하다.

데이터 증강(Data Augmentation)은 객체의 위치, 크기, 방향, 조명, 배경에 변화를 도입하여 다중 레이블 일반화(Multi-label Generalization)를 향상시킬 수 있다. 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 색상 변환(Color Transformation), 기하학적 연산(Geometric Operation)이 일반적으로 사용된다. 그러나 다중 레이블 증강에서는 이미지의 일부를 제거하는 과정에서 하나 이상의 양성 레이블과 연결된 객체가 함께 제거될 수 있으므로 추가적인 주의가 필요하다. 변환된 이미지와 목표 벡터(Target Vector)의 의미론적 일관성을 유지해야 한다.

합성곱 신경망(Convolutional Neural Network)은 연속적인 합성곱 블록(Convolutional Block)을 통해 계층적 시각 특징(Hierarchical Visual Feature)을 추출한다. 초기 계층은 경계, 질감, 색상, 지역적 구조를 포착하며, 심층 계층은 더욱 추상화된 객체 및 장면 표현(Object and Scene Representation)을 학습한다. 이렇게 생성된 특징 표현은 여러 개의 독립적인 범주 예측을 지원할 수 있을 만큼 충분한 정보를 포함해야 한다. ResNet, EfficientNet, ConvNeXt 및 기타 사전 학습 백본(Pretrained Backbone)은 이러한 목적을 위한 효과적인 출발점을 제공할 수 있다.

다중 레이블 학습(Multi-label Learning)을 위한 분류 헤드(Classification Head)는 기존 다중 클래스 출력 계층과 다르다. 상호 배타적인 확률 분포(Mutually Exclusive Probability Distribution)를 생성하는 대신, 신경망은 각각의 대상 범주에 대응하는 K개의 독립적인 로짓(Independent Logit)을 출력한다. 각 로짓은 해당 레이블이 존재한다는 모델의 증거를 나타낸다. 따라서 하나의 이미지에서 동시에 활성화될 수 있는 레이블의 수와 관계없이 출력 계층은 K개의 유닛(Unit)으로 구성된다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 각각의 로짓을 0과 1 사이의 독립적인 확률로 변환한다. 소프트맥스(Softmax)와 달리 시그모이드는 서로 다른 범주의 확률 합이 1이 되도록 강제하지 않는다. 따라서 여러 범주가 동시에 높은 확률을 받을 수 있다. 이러한 동작은 한 범주의 존재가 다른 범주의 존재를 반드시 배제하지 않는 다중 레이블 문제(Multi-label Problem)의 특성을 정확하게 반영한다.

이진 교차 엔트로피(Binary Cross-entropy)는 다중 레이블 분류의 표준 손실 함수(Standard Loss Function)이다. 이 함수는 각 범주의 예측값을 해당하는 이진 정답 레이블(Binary Ground-truth Label)과 비교하여 독립적으로 평가한다. 개별 범주의 손실은 일반적으로 평균 또는 합산되어 전체 학습 목적 함수(Overall Training Objective)를 구성한다. 이를 통해 신경망은 하나의 최적화 과정에서 양성 범주와 음성 범주에 대한 예측을 모두 학습할 수 있다.

로짓을 포함한 이진 교차 엔트로피(Binary Cross-entropy with Logits)는 딥러닝 프레임워크(Deep Learning Framework)에서 일반적으로 직접 구현되어 사용된다. 이 방식은 시그모이드 연산과 이진 교차 엔트로피 계산을 수치적으로 안정적인 방식으로 결합한다. 따라서 손실을 계산할 때 모델은 시그모이드를 명시적으로 적용하지 않은 원시 로짓(Raw Logit)을 반환할 수 있다. 확률 추정값을 해석하거나 임계값 기반 결정을 수행해야 하는 검증 및 추론 과정에서는 시그모이드 함수를 적용한다.

학습 루프(Training Loop)는 순전파(Forward Propagation), 손실 계산(Loss Computation), 역전파(Backpropagation), 최적화 알고리즘 갱신(Optimizer Update)을 포함하는 일반적인 지도학습 구조를 따른다. 그러나 목표값 표현(Target Representation)과 손실 계산 방식은 다중 클래스 분류와 다르다. 각각의 미니배치(Mini-batch)는 이미지와 이에 대응하는 다중 핫 레이블 벡터(Multi-hot Label Vector)를 포함한다. 모델은 존재하는 범주의 확률을 높이는 동시에 존재하지 않는 범주의 확률을 낮추도록 학습된다.

예측 임계값(Prediction Threshold)은 개별 범주가 존재하는 것으로 판단할지를 결정한다. 간단한 기준 모델(Baseline Model)은 모든 범주에 0.5의 임계값을 적용하며, 이 값보다 크거나 같은 확률을 가진 레이블을 양성으로 분류한다. 그러나 동일한 임계값이 반드시 최적이라는 보장은 없다. 범주마다 확률 분포(Probability Distribution), 샘플 빈도(Sample Frequency), 오류 비용(Error Cost)이 다를 수 있으므로 범주별 임계값 최적화(Category-specific Threshold Optimization)가 유용하다.

임계값 선택(Threshold Selection)은 독립적인 테스트 데이터셋이 아니라 검증 데이터를 사용하여 수행해야 한다. 각각의 범주에 대해 다양한 임계값에서 정밀도(Precision), 재현율(Recall), F1 점수(F1-score)를 계산할 수 있다. 이후 응용 요구사항(Application Requirement)에 따라 거짓 양성(False Positive)과 거짓 음성(False Negative) 사이에서 선호하는 균형을 제공하는 임계값을 선택할 수 있다. 안전이 중요한 시스템(Safety-critical System)에서는 재현율에 더 높은 중요도를 부여할 수 있으며, 신뢰도 높은 양성 탐지가 필요한 응용 분야에서는 정밀도를 우선시할 수 있다.

클래스 불균형(Class Imbalance)은 다중 레이블 분류에서 가장 중요한 문제 중 하나이다. 개별 범주의 출현 빈도는 상당히 다를 수 있으며, 양성 샘플(Positive Sample)이 음성 샘플(Negative Sample)보다 훨씬 적을 수도 있다. 적절한 조정 없이 학습된 모델은 음성 레이블을 과도하게 예측하는 방법을 학습할 수 있다. 이러한 전략은 겉보기에는 낮은 손실을 생성할 수 있기 때문이다. 결과적으로 드물지만 중요한 범주는 최적화 과정에서 충분한 관심을 받지 못할 수 있다.

다중 레이블 클래스 불균형(Multi-label Class Imbalance)은 여러 가지 전략으로 해결할 수 있다. 양성 클래스 가중치(Positive Class Weighting)는 충분히 표현되지 않은 양성 레이블과 관련된 오류의 기여도를 증가시킨다. 오버샘플링(Oversampling)은 희귀 범주를 포함하는 이미지의 출현 빈도를 높일 수 있으며, 균형 배치 샘플링(Balanced Batch Sampling)은 학습 배치 내에서 선택된 레이블의 표현 비율을 향상시킬 수 있다. 초점 손실(Focal Loss)은 어려운 샘플을 강조하고 쉽게 분류되는 샘플의 기여도를 줄이는 또 다른 방법을 제공한다.

레이블 동시 출현(Label Co-occurrence)은 다중 레이블 학습에 추가적인 복잡성을 도입한다. 특정 범주는 물리적, 환경적, 의미론적 관계로 인해 자주 함께 나타난다. CNN은 공유된 특징 표현(Shared Feature Representation)을 통해 이러한 관계를 암묵적으로 학습할 수 있지만, 강한 의존성은 바람직하지 않은 예측 편향(Prediction Bias)을 유발할 수도 있다. 예를 들어, 모델은 시각적 증거가 약하거나 실제로 존재하지 않는데도 자주 연관되는 범주를 예측할 수 있다.

명시적인 레이블 의존성 모델링(Explicit Label Dependency Modeling)은 기본적인 다중 레이블 CNN 아키텍처를 확장할 수 있다. 분류기 체인(Classifier Chain), 그래프 기반 방법(Graph-based Method), 어텐션 메커니즘(Attention Mechanism)은 범주 사이의 관계를 표현할 수 있다. 그래프 신경망(Graph Neural Network)은 범주를 연결된 노드(Connected Node)로 모델링하고 이들의 의미론적 관계를 학습할 수 있다. 이러한 방법은 범주 간 의존성이 의미 있는 경우 인식 성능을 향상시킬 수 있지만, 추가적인 아키텍처 복잡도와 계산 요구사항을 발생시킨다.

다중 레이블 분류는 계층적 레이블 구조(Hierarchical Label Structure)도 통합할 수 있다. 범주는 광범위한 개념, 구체적인 객체 유형, 속성, 맥락적 상태(Contextual Condition)를 나타낼 수 있다. 예를 들어, 하나의 이미지에 차량(Vehicle), 트럭(Truck), 빨간색(Red), 야외(Outdoor), 산업 환경(Industrial Environment)이라는 레이블을 할당할 수 있다. 계층적 모델링(Hierarchical Modeling)은 관련 레이블 사이의 일관성을 유지하고 서로 다른 의미론적 수준(Semantic Level)에서 예측을 지원할 수 있다.

다중 레이블 분류의 평가는 여러 개의 동시 예측(Multiple Simultaneous Prediction)을 고려하는 지표를 필요로 한다. 일반적인 다중 클래스 분류의 정확도와 달리, 완전 일치 정확도(Exact Match Accuracy)는 예측된 전체 레이블 집합이 실제 정답 레이블 집합과 완전히 일치해야 한다. 하나의 잘못된 레이블이나 누락된 레이블만 존재해도 전체 예측이 틀린 것으로 처리되기 때문에 엄격한 평가 지표이다. 완전한 예측 일관성(Complete Prediction Consistency)을 측정하는 데 유용하지만, 부분적인 분류 성공(Partial Classification Success)을 과소평가할 수 있다.

정밀도, 재현율, F1 점수는 일반적으로 각 범주별로 계산한 후 데이터셋 전체에 대해 집계한다. 매크로 평균(Macro-average) 지표는 모든 범주에 동일한 중요도를 부여하므로 희귀 레이블 평가에 유용하다. 마이크로 평균(Micro-average) 지표는 최종 점수를 계산하기 전에 모든 범주의 참 양성(True Positive), 거짓 양성(False Positive), 거짓 음성(False Negative)을 통합한다. 가중 평균(Weighted Average)은 각 범주의 상대적인 샘플 수를 고려한다.

평균 정밀도(Mean Average Precision, mAP)는 다중 레이블 분류에서 중요한 평가 지표이다. 각 범주의 평균 정밀도(Average Precision)는 서로 다른 신뢰도 임계값(Confidence Threshold)에서 예측 순위를 고려하여 정밀도-재현율 곡선(Precision-Recall Curve) 아래의 면적을 측정한다. 이러한 범주별 값을 평균하면 전체 순위 성능(Ranking Performance)을 평가할 수 있다. 임계값에 직접적으로 의존하는 지표와 달리 mAP는 모델이 양성 샘플을 음성 샘플보다 얼마나 효과적으로 높은 순위에 배치하는지를 평가한다.

정밀도-재현율 곡선은 양성 레이블이 상대적으로 드문 경우 특히 유용한 정보를 제공한다. 이 곡선은 다양한 결정 임계값(Decision Threshold)에서 재현율이 증가함에 따라 정밀도가 어떻게 변화하는지를 보여준다. 수신자 조작 특성 곡선(Receiver Operating Characteristic Curve)과 ROC 곡선 아래 면적(Area Under the ROC Curve)도 양성 샘플과 음성 샘플 사이의 판별 능력(Discrimination)을 평가하는 데 사용할 수 있다. 그러나 심각한 클래스 불균형이 존재하면 ROC 기반 지표가 실제보다 낙관적으로 나타날 수 있으므로 정밀도-재현율 분석이 특히 중요하다.

혼동 행렬 분석(Confusion Matrix Analysis)은 각각의 레이블을 독립적인 이진 분류 문제(Binary Classification Problem)로 취급하여 개별 범주별로 수행할 수 있다. 이를 통해 각 레이블에 대해 참 양성, 거짓 양성, 참 음성(True Negative), 거짓 음성의 결과를 생성한다. 이러한 결과를 검토하면 과도한 오탐(False Detection), 객체 누락(Missed Object), 관련된 시각적 개념 사이의 불충분한 판별 능력을 가진 범주를 식별할 수 있다.

오류 분석(Error Analysis)은 개별 레이블 오류와 잘못된 예측 조합을 모두 고려해야 한다. 모델은 이미지에 포함된 대부분의 객체를 올바르게 식별하면서도 작거나 부분적으로 가려진 객체를 놓칠 수 있다. 또한 실제로 존재하지 않는 시각적으로 연관된 범주를 예측할 수도 있다. 이러한 사례를 조사하면 주석 문제(Annotation Problem), 불충분한 시각적 해상도(Insufficient Visual Resolution), 약한 특징 추출(Weak Feature Extraction), 잘못된 임계값 선택(Incorrect Threshold Selection)을 구별하는 데 도움이 된다.

확률 보정(Probability Calibration)도 중요한 고려 사항이다. 예측 확률이 0.8이라면 이상적으로는 유사한 예측 결과 중 약 80%가 실제 양성 결과에 해당해야 한다. 그러나 신경망이 자동으로 정확하게 보정되는 것은 아니다. 온도 스케일링(Temperature Scaling)과 기타 보정 방법은 예측 신뢰도(Predicted Confidence)와 관찰된 실제 빈도(Observed Frequency) 사이의 일치도를 향상시킬 수 있다. 확률이 위험 평가(Risk Assessment)나 후속 의사결정(Downstream Decision-making)에 사용되는 경우 확률 보정은 특히 유용하다.

체크포인트 선택(Checkpoint Selection)은 의도된 응용 분야에 적합한 평가 지표를 고려해야 한다. 검증 mAP, 매크로 F1 점수, 마이크로 F1 점수, 범주별 성능 지표(Category-specific Performance Metric)는 전체 손실만을 사용하는 것보다 더 적합할 수 있다. 모델 매개변수, 최적화 알고리즘 상태, 스케줄러 구성, 임계값, 레이블 매핑(Label Mapping)을 저장하면 재현성과 일관된 추론 동작을 지원할 수 있다.

추론(Inference)은 모든 대상 범주의 존재 가능성을 추정하는 확률 벡터(Probability Vector)를 생성한다. 시스템은 선택된 임계값을 각각의 확률에 적용하여 존재하는 것으로 분류된 범주를 반환한다. 응용 분야에 따라 출력에는 신뢰도 값(Confidence Value), 범주 식별자(Category Identifier), 후속 처리 시스템(Downstream Processing System)에 필요한 메타데이터가 포함될 수 있다.

산업 비전 응용 분야(Industrial Vision Application)에서 다중 레이블 분류는 하나의 제조 부품에 동시에 존재하는 여러 상태를 식별할 수 있다. 하나의 제품에 긁힘(Scratch), 얼룩(Stain), 변형(Deformation)이 동시에 존재할 수 있다. 자율 시스템(Autonomous System)에서는 하나의 장면에 차량, 보행자, 도로 표시(Road Marking), 교통 표지판(Traffic Sign), 환경 속성(Environmental Attribute)이 함께 존재할 수 있다. 다중 레이블 분류는 이러한 동시적인 시각적 개념을 표현하기 위한 실용적인 메커니즘을 제공한다.

그러나 이미지 수준 다중 레이블 분류(Image-level Multi-label Classification)는 각 객체나 상태의 정확한 공간적 위치(Spatial Location)를 식별하지 않는다. 해당 범주가 이미지의 어느 위치에든 존재하는지만 판단한다. 정확한 위치 정보가 필요한 경우 객체 탐지(Object Detection)나 인스턴스 세그멘테이션(Instance Segmentation)을 분류와 통합해야 한다. 이러한 차이는 로보틱스, 제조, 자율 시스템을 위한 완전한 컴퓨터 비전 시스템(Computer Vision System)을 설계할 때 중요하다.

다중 레이블 분류(Multi-label Classification)는 궁극적으로 하나의 범주를 선택하는 CNN 기반 이미지 인식(CNN-based Image Recognition)을 여러 개의 시각적 개념이 동시에 존재하는 상황을 이해하는 방식으로 확장한다. 이를 성공적으로 구현하려면 적절한 데이터셋 주석(Dataset Annotation), 독립적인 시그모이드 출력(Independent Sigmoid Output), 이진 교차 엔트로피 최적화(Binary Cross-entropy Optimization), 범주별 임계값 선택(Category-specific Threshold Selection), 클래스 불균형 관리(Class Imbalance Management), 다중 레이블 평가 지표(Multi-label Evaluation Metric)가 필요하다. 이러한 기능은 복잡한 장면과 동시에 존재하는 여러 상태를 해석해야 하는 고급 시각 인식 시스템(Advanced Visual Recognition System)을 구축하기 위한 필수적인 기반을 제공한다.

## 09.06 Imbalanced Image Classification [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

불균형 이미지 분류(Imbalanced Image Classification)는 서로 다른 범주에 속하는 학습 샘플의 수가 상당히 차이 나는 컴퓨터 비전(Computer Vision)의 어려운 문제이다. 균형 잡힌 데이터셋(Balanced Dataset)에서는 각 범주가 비교적 유사한 수의 이미지를 포함한다. 그러나 불균형 데이터셋(Imbalanced Dataset)에서는 일부 범주가 수천 개의 샘플을 포함하는 반면, 다른 범주는 극히 적은 수의 샘플만 포함할 수 있다. 이러한 불균등한 분포는 합성곱 신경망(Convolutional Neural Networks, CNNs)이 빈번하게 등장하는 범주를 선호하는 편향된 결정 경계(Biased Decision Boundary)를 학습하도록 만들 수 있다.

클래스 불균형(Class Imbalance)은 실제 이미지 분류 응용 분야에서 흔히 발생한다. 산업 검사 데이터셋(Industrial Inspection Dataset)은 결함이 있는 샘플보다 정상 제품 이미지가 훨씬 많은 경우가 많다. 의료 영상 데이터셋(Medical Imaging Dataset)은 희귀 질환 사례보다 건강한 사례를 훨씬 많이 포함하는 경우가 많다. 자율주행 데이터셋(Autonomous Driving Dataset)은 도로와 차량 이미지가 풍부한 반면, 비정상적인 장애물이나 위험한 상황의 사례는 상대적으로 적을 수 있다. 이러한 분포는 인위적인 실험 설계가 아니라 실제 데이터 수집 환경을 반영한다.

불균형 분류(Imbalanced Classification)의 주요 과제는 일반적인 학습 목적 함수(Training Objective)가 모델로 하여금 다수 범주(Majority Category)를 우선시하도록 유도할 수 있다는 점이다. 지배적인 클래스가 대부분의 학습 샘플을 차지하면 해당 클래스의 예측 오류가 전체 손실(Overall Loss)의 상당 부분을 차지할 수 있다. 결과적으로 최적화 과정은 소수 범주(Minority Category)를 무시하면서 다수 범주의 성능만 향상시킬 수 있다. 이러한 모델은 희귀하지만 중요한 클래스에 대한 인식 능력이 낮음에도 불구하고 겉보기에는 만족스러운 전체 정확도(Overall Accuracy)를 달성할 수 있다.

클래스 불균형은 데이터셋의 다른 난이도 요인과 구분해야 한다. 특정 범주가 상대적으로 적은 샘플을 포함하더라도 시각적 특성이 뚜렷하다면 쉽게 인식할 수 있다. 반대로 자주 등장하는 범주라도 외관의 변화가 매우 크다면 여전히 인식하기 어려울 수 있다. 따라서 효과적인 불균형 분류를 위해서는 샘플 빈도(Sample Frequency), 클래스 내부 변동성(Intra-class Variation), 클래스 간 유사성(Inter-class Similarity), 주석 품질(Annotation Quality), 각 범주의 운영상 중요성(Operational Importance)을 함께 고려해야 한다.

불균형 문제를 해결하기 위한 첫 번째 단계는 데이터셋 분포를 조사하는 것이다. 각 범주에 포함된 이미지 수를 계산하고 비교해야 한다. 클래스 빈도 통계(Class Frequency Statistics)는 지배적인 클래스, 소수 클래스, 잠재적으로 충분히 표현되지 않은 범주를 파악할 수 있도록 한다. 대표 샘플에 대한 시각적 검토(Visual Inspection)를 추가로 수행하면 희귀 범주가 객체 외관, 조명, 크기, 방향, 배경 조건에서 충분한 다양성을 포함하는지 확인할 수 있다.

불균형 비율(Imbalance Ratio)은 다수 범주와 소수 범주 사이의 차이를 정량적으로 설명한다. 일반적으로 가장 많은 샘플을 포함하는 클래스의 수를 가장 적은 샘플을 포함하는 클래스의 수로 나누어 계산한다. 불균형 비율이 클수록 분포가 불균등하다는 것을 의미한다. 그러나 중간 수준의 빈도를 가진 여러 범주가 존재하는 경우 이 단일 값만으로는 전체 분포를 충분히 설명할 수 없다.

긴 꼬리 분포(Long-tailed Distribution)는 대규모 이미지 데이터셋에서 자주 관찰된다. 소수의 범주에는 많은 학습 샘플이 포함되는 반면, 나머지 범주는 점차 낮은 빈도로 나타난다. 이러한 패턴은 범주별로 서로 다른 학습 조건을 형성한다. 빈번하게 등장하는 클래스는 반복적인 기울기 갱신(Gradient Update)을 받지만, 희귀 범주는 최적화 과정에 상대적으로 적은 정보를 제공한다.

데이터셋 분할(Dataset Splitting)은 기본적인 클래스 분포를 보존하면서 학습, 검증, 테스트 하위 집합에 모든 범주가 충분히 포함되도록 해야 한다. 계층적 샘플링(Stratified Sampling)은 일반적으로 각 하위 집합에서 클래스 비율을 유지하는 데 사용된다. 그러나 극히 희귀한 범주는 추가적인 주의가 필요하다. 무작위 분할(Random Partitioning)로 인해 신뢰할 수 있는 평가에 필요한 샘플이 충분히 확보되지 않을 수 있기 때문이다. 일부 경우에는 반복적인 계층적 실험(Repeated Stratified Experiment)이나 신중하게 문서화된 교차 검증(Cross-validation)을 통해 더욱 안정적인 성능 추정값을 얻을 수 있다.

데이터 품질(Data Quality)은 소수 범주에서 특히 중요하다. 범주에 이미지가 매우 적으면 소수의 잘못된 레이블 샘플도 학습 과정에 상당한 영향을 미칠 수 있다. 따라서 균형 조정 기법(Balancing Technique)을 적용하기 전에 누락된 주석, 모호한 클래스 정의(Class Definition), 중복 이미지, 일관되지 않은 레이블링을 조사해야 한다. 품질이 낮은 샘플의 수를 증가시키면 모델 성능이 향상되기는커녕 오히려 악화될 수 있다.

데이터 수준 균형 조정(Data-level Balancing)은 모델 학습 이전 또는 학습 도중에 학습 데이터셋의 구성을 수정한다. 오버샘플링(Oversampling)은 소수 범주의 표현 비율을 높이는 반면, 언더샘플링(Undersampling)은 다수 범주의 기여도를 감소시킨다. 이러한 방법은 학습 배치(Training Batch)를 더욱 균형 있게 구성하고 최적화 과정에서 소수 샘플이 충분히 활용되도록 할 수 있다. 그러나 과도한 균형 조정은 정보의 중복을 유발하거나 가치 있는 다수 클래스의 다양성을 제거할 수 있다.

무작위 오버샘플링(Random Oversampling)은 소수 클래스 이미지를 더 자주 샘플링하는 간단한 방법이다. 기존 데이터를 제거하지 않고 해당 클래스의 학습 기여도를 증가시킨다. 그러나 동일한 이미지를 반복적으로 제공하면 특히 소수 범주에 고유한 이미지가 매우 적은 경우 과적합(Overfitting)이 발생할 수 있다. 데이터 증강(Data Augmentation)은 오버샘플링된 이미지의 시각적 변형을 생성하면서 원래의 의미론적 레이블(Semantic Label)을 보존하여 이러한 문제를 줄일 수 있다.

무작위 언더샘플링(Random Undersampling)은 다수 범주에서 선택되는 샘플 수를 감소시킨다. 이를 통해 학습 시간을 줄이고 지배적인 클래스가 최적화 과정을 압도하는 현상을 방지할 수 있다. 그러나 다수 샘플을 지나치게 제거하면 중요한 시각적 다양성이 사라지고 정상적인 변화를 인식하는 모델의 능력이 약화될 수 있다. 따라서 모든 범주의 이미지 수를 정확하게 동일하게 만드는 방식보다는 선택적으로 적용해야 한다.

균형 배치 샘플링(Balanced Batch Sampling)은 학습 중 클래스 표현 비율을 제어하는 또 다른 방법이다. 전체 학습 데이터셋의 범주별 빈도를 동일하게 구성하는 대신, 데이터 로더(Data Loader)가 사전에 정의된 샘플링 분포(Sampling Distribution)에 따라 미니배치(Mini-batch)를 선택한다. 이를 통해 검증과 테스트에서는 원본 데이터셋을 보존하면서 개별 최적화 단계에서 소수 범주가 더 자주 등장하도록 할 수 있다.

이미지 증강(Image Augmentation)은 소수 클래스 학습에서 유효한 시각적 다양성을 증가시킬 수 있기 때문에 특히 중요하다. 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 회전(Rotation), 색상 변환(Color Transformation), 기하학적 수정(Geometric Modification)은 추가적인 학습 변형을 생성할 수 있다. Mixup, CutMix, RandAugment와 같은 고급 기법은 일반화 성능(Generalization Performance)을 더욱 향상시킬 수 있다. 그러나 특히 희귀 결함이나 미세한 시각적 이상을 다룰 때는 변환이 대상 범주의 정의적 특성(Defining Characteristic)을 보존해야 한다.

클래스 인식형 증강(Class-aware Augmentation)은 범주의 특성에 따라 변환 전략을 조정한다. 예를 들어, 작은 표면 균열(Surface Crack)은 국소적인 기하학적 형태와 가시성을 보존하는 변환이 필요할 수 있다. 강한 자르기나 과도한 크기 조정은 결함을 제거하여 연결된 레이블을 무효화할 수 있다. 따라서 소수 클래스 증강은 모든 범주에 동일한 변환을 무차별적으로 적용하는 대신 각 범주의 의미론적 및 공간적 특성을 고려하여 설계해야 한다.

실제 소수 클래스 샘플을 수집하기 어렵거나 비용이 많이 드는 경우 합성 데이터 생성(Synthetic Data Generation)을 통해 추가적인 학습 샘플을 확보할 수 있다. 생성적 적대 신경망(Generative Adversarial Networks, GANs), 확산 모델(Diffusion Models), 기타 생성형 접근 방식(Generative Approach)은 선택된 시각적 특성을 가진 인공 이미지를 생성할 수 있다. 합성 샘플은 제한된 데이터셋을 확장하는 데 도움이 될 수 있지만, 비현실적인 질감, 반복적인 패턴, 잘못된 의미론적 관계를 포함할 수도 있다. 생성된 이미지는 학습 데이터에 포함하기 전에 검증해야 한다.

특징 공간 증강(Feature-space Augmentation)은 제한된 소수 클래스 표현을 해결하기 위한 또 다른 접근 방식이다. 이미지 픽셀을 직접 수정하는 대신 사전 학습된 백본(Pretrained Backbone)에서 추출한 특징 벡터(Feature Vector)를 보간하거나 샘플링하여 추가적인 표현을 생성한다. 이러한 방법은 소수 클래스 특징의 다양성을 증가시키는 데 도움이 될 수 있지만, 효과는 학습된 특징 공간이 실제 범주 구조를 얼마나 정확하게 표현하는지에 따라 달라진다.

알고리즘 수준 균형 조정(Algorithm-level Balancing)은 데이터셋의 이미지 수를 변경하는 대신 학습 목적 함수(Training Objective)를 수정한다. 클래스 가중 교차 엔트로피(Class-weighted Cross-entropy)는 클래스 빈도나 운영 요구사항에 따라 분류 오류에 서로 다른 중요도를 부여한다. 소수 클래스의 오류에는 더 높은 가중치가 부여되어 최적화 알고리즘이 충분히 표현되지 않은 범주에 더 많은 관심을 기울이도록 유도한다. 이 방법은 원본 데이터셋을 보존하면서 개별 샘플이 전체 손실에 기여하는 상대적인 비중을 변경한다.

일반적인 클래스 가중치 전략(Class-weighting Strategy)은 각 범주의 역빈도(Inverse Frequency)를 사용한다. 특정 범주의 샘플 수가 적을수록 해당 손실에 더 높은 가중치를 부여한다. 그러나 극히 희귀한 클래스에 직접적인 역빈도 가중치를 적용하면 값이 지나치게 커져 최적화가 불안정해질 수 있다. 정규화(Normalization), 가중치 제한(Weight Clipping), 제곱근 역빈도(Square-root Inverse Frequency), 유효 샘플 수 기반 가중치(Effective-number-based Weighting)는 보다 통제된 대안을 제공할 수 있다.

초점 손실(Focal Loss)은 불균형 이미지 분류에서 중요한 또 다른 기법이다. 기존 교차 엔트로피 목적 함수에 모델이 이미 높은 신뢰도로 분류한 샘플의 기여도를 감소시키는 조정 항을 추가한다. 어려운 샘플은 최적화 과정에서 상대적으로 더 많은 관심을 받는다. 이는 다수 클래스에 쉽고 단순한 샘플이 많고 소수 클래스에는 어려운 샘플이 적은 데이터셋에서 특히 유용할 수 있다.

클래스 균형 손실(Class-balanced Loss) 방법은 동일한 범주에서 반복되는 샘플이 제공하는 추가 정보의 감소 효과를 고려하려고 한다. 유효 샘플 수 기반 가중치(Effective-number-based Weighting)는 범주의 샘플 수를 함수에 적용하여 각 클래스의 상대적 중요도를 결정한다. 직접적인 역빈도 가중치와 비교하면 충분히 표현되지 않은 범주를 강조하면서도 지나치게 극단적인 가중치를 생성하지 않을 수 있다.

마진 기반 분류 방법(Margin-based Classification Method)은 결정 경계(Decision Boundary)의 기하학적 구조를 수정하여 소수 범주의 인식 성능을 향상시킬 수 있다. 이러한 방법은 클래스 빈도나 범주 난이도에 따라 분류 마진(Classification Margin)을 조정한다. 특정 소수 클래스에 더 큰 마진을 부여하면 더욱 강력한 특징 분리를 유도할 수 있다. 그러나 마진 조정이 지나치면 시각적으로 유사한 범주 사이의 성능이 저하될 수 있으므로 신중하게 조정해야 한다.

로짓 조정(Logit Adjustment)은 클래스 사전 확률(Class Prior Probability)의 차이를 보정하는 또 다른 접근 방식이다. 학습 또는 추론 과정에서 클래스별 오프셋(Class-dependent Offset)을 분류 로짓에 적용하여 빈번하게 등장하는 범주에 대한 모델의 선호도를 수정한다. 이는 학습 분포와 배포 분포(Deployment Distribution)가 다른 경우 소수 클래스 인식 성능을 향상시킬 수 있다. 이러한 조정은 실제 세계의 모든 범주가 동일한 빈도로 발생해야 한다고 가정하기보다는 의도된 목표 분포(Target Distribution)를 반영해야 한다.

전이 학습(Transfer Learning)은 소수 범주의 학습 데이터가 제한적인 경우 특히 유용하다. ImageNet과 같은 대규모 데이터셋으로 사전 학습된 CNN은 경계, 질감, 형태, 객체 구조를 포함한 일반적인 시각적 표현(General Visual Representation)을 이미 학습한 상태이다. 이러한 백본을 도메인 특화 불균형 데이터(Domain-specific Imbalanced Data)로 미세 조정(Fine-tuning)하면 유용한 분류 성능을 달성하는 데 필요한 학습 정보의 양을 줄일 수 있다.

단계적 미세 조정(Staged Fine-tuning) 전략은 사전 학습된 CNN을 적응시키는 과정에서 안정성을 향상시킬 수 있다. 초기에는 사전 학습된 백본을 고정하고 새로운 분류 헤드(Classification Head)를 학습시킬 수 있다. 이후 선택된 백본 계층이나 전체 신경망을 고정 해제(Unfreeze)하고 더 작은 학습률을 사용하여 미세 조정할 수 있다. 이러한 접근 방식은 초기 최적화 과정에서 유용한 사전 학습 표현이 손상될 위험을 줄여준다.

불균형 분류의 평가는 전체 정확도(Overall Accuracy) 이상의 지표를 필요로 한다. 데이터셋의 불균형이 심각한 경우 다수 범주만 예측하는 모델도 높은 점수를 얻을 수 있으므로 정확도는 오해를 유발할 수 있다. 따라서 평가에는 클래스별 정밀도(Precision), 재현율(Recall), F1 점수(F1-score), 혼동 행렬 분석(Confusion Matrix Analysis)을 포함하여 범주별 성능 차이를 파악해야 한다.

정밀도(Precision)는 양성으로 예측한 결과 중 실제로 올바른 예측의 비율을 측정하며, 재현율(Recall)은 실제 양성 샘플 중 성공적으로 식별된 비율을 측정한다. 소수 클래스 인식에서는 희귀 범주를 놓치는 것이 심각한 결과를 초래할 수 있으므로 재현율이 특히 중요하다. 그러나 재현율을 높이면 거짓 양성(False Positive)도 증가할 수 있다. 따라서 응용 분야의 운영 요구사항에 따라 정밀도와 재현율을 함께 해석해야 한다.

매크로 평균 F1 점수(Macro-averaged F1-score)는 각 범주의 F1 점수를 개별적으로 계산한 후 모든 범주에 동일한 중요도를 부여하여 평균을 계산한다. 이를 통해 다수 클래스가 최종 평가 결과를 지배하는 현상을 방지한다. 마이크로 평균 F1 점수(Micro-averaged F1-score)는 지표를 계산하기 전에 모든 범주의 분류 결과를 통합하여 전체 예측 규모를 강조한다. 가중 F1 점수(Weighted F1-score)는 각 범주에 포함된 샘플 수를 고려한다.

균형 정확도(Balanced Accuracy)는 범주별 재현율의 평균을 계산하는 또 다른 유용한 평가 지표이다. 일반적인 정확도와 달리 샘플 빈도와 관계없이 각 클래스에 동일한 중요도를 부여한다. 따라서 범주별 분포가 크게 다른 데이터셋에서 학습된 모델을 비교할 때 특히 유용하다. 인식하기 어려운 범주를 식별하기 위해 클래스별 재현율(Per-class Recall)도 함께 보고해야 한다.

혼동 행렬(Confusion Matrix)은 분류 오류에 관련된 구체적인 범주를 보여준다. 불균형 데이터셋에서는 소수 클래스 샘플이 지속적으로 지배적인 범주에 할당되는지를 확인할 수 있다. 정규화된 혼동 행렬(Normalized Confusion Matrix)은 각 범주의 실제 샘플 수를 기준으로 분류 결과를 표현하므로 특히 유용하다. 이를 통해 클래스 빈도가 상당히 다른 경우에도 의미 있는 비교가 가능하다.

정밀도-재현율 곡선(Precision-recall Curve)은 서로 다른 결정 임계값(Decision Threshold)에 따른 모델 동작에 관한 추가적인 정보를 제공한다. 평균 정밀도(Average Precision, AP)는 개별 범주의 정밀도-재현율 곡선 아래 면적을 측정하며, 평균 정밀도(mAP)는 모든 범주의 AP 값을 평균한다. 이러한 지표는 양성 샘플이 희귀한 경우 특히 유용하며, 클래스 불균형 환경에서 정밀도와 재현율 사이의 관계를 강조한다.

임계값 최적화(Threshold Optimization)는 소수 클래스의 성능을 추가로 향상시킬 수 있다. 모든 범주에 동일한 확률 임계값을 적용하는 대신 검증 데이터를 사용하여 범주별 임계값(Category-specific Threshold)을 결정할 수 있다. 더 낮은 임계값은 희귀 범주의 재현율을 향상시킬 수 있으며, 더 높은 임계값은 빈번한 범주의 거짓 양성을 줄일 수 있다. 임계값 선택은 서로 다른 분류 오류의 상대적인 비용을 반영해야 한다.

확률 보정(Calibration)은 클래스 불균형이 예측 확률의 신뢰성에 영향을 미칠 수 있기 때문에 중요하다. 모델은 소수 범주의 확률을 체계적으로 과소평가하거나 다수 클래스에 대해 지나치게 확신하는 예측을 생성할 수 있다. 보정 방법은 예측 신뢰도(Predicted Confidence)를 실제 관찰 빈도(Observed Frequency)에 맞추는 데 도움이 될 수 있다. 그러나 전체적인 보정 결과가 클래스별 오류를 숨길 수 있으므로 개별 범주에 대한 보정도 별도로 평가해야 한다.

산업 검사(Industrial Inspection)에서 불균형 분류는 정상 제품과 여러 희귀 결함 범주를 구별하는 문제를 자주 포함한다. 대부분 정상 샘플로 학습된 모델은 전체 정확도가 높더라도 비정상적인 결함을 인식하지 못할 수 있다. 따라서 평가에서는 결함별 재현율(Defect-specific Recall), 거짓 음성 비율(False-negative Rate), 서로 다른 결함 유형을 구별하는 능력을 강조해야 한다.

의료 영상(Medical Imaging)에서는 희귀 질환과 비정상 소견이 유사한 문제를 발생시킨다. 분류기는 특정 병리학적 상태(Pathological Condition)의 샘플보다 건강한 이미지(Healthy Image)를 훨씬 많이 접할 수 있다. 희귀한 이상 소견을 놓치는 것은 건강한 이미지를 의심스러운 이미지로 잘못 식별하는 것보다 더 심각한 결과를 초래할 수 있다. 따라서 임계값 선택, 민감도 분석(Sensitivity Analysis), 클래스 인식형 학습(Class-aware Training), 독립적인 임상 검증(Independent Clinical Validation)이 특히 중요하다.

자율 시스템(Autonomous System)에서는 흔하지 않은 도로 조건, 비정상적인 장애물, 희귀한 교통 상황이 학습 데이터셋에서 충분히 표현되지 않을 수 있다. 이러한 사건은 드물게 발생하더라도 시스템 안전(System Safety)을 위해 인식하는 것이 매우 중요할 수 있다. 목표 지향적인 데이터 수집(Targeted Data Collection), 합성 시나리오 생성(Synthetic Scenario Generation), 클래스 인식형 샘플링(Class-aware Sampling), 종합적인 평가를 결합하면 이러한 드문 상황을 인식하는 능력을 향상시킬 수 있다.

신뢰할 수 있는 불균형 분류 실험(Imbalanced Classification Experiment)은 수정하지 않은 기준 모델(Unmodified Baseline)과 여러 균형 조정 전략을 비교해야 한다. 실험에서는 무작위 오버샘플링, 균형 샘플링, 가중 교차 엔트로피(Weighted Cross-entropy), 초점 손실, 강화된 데이터 증강, 전이 학습을 조사할 수 있다. 특정 방법의 성능 개선 효과를 명확하게 확인할 수 있도록 모든 실험에서 일관된 데이터셋 분할과 평가 프로토콜을 유지해야 한다.

체크포인트 선택(Checkpoint Selection)은 전체 검증 정확도에만 의존하지 않고 의도된 응용 분야를 반영하는 지표를 사용해야 한다. 매크로 F1 점수, 균형 정확도, 소수 클래스 재현율(Minority-class Recall), 신중하게 정의된 복합 지표(Composite Metric)가 더욱 적절한 선택 기준을 제공할 수 있다. 선택된 모델은 배포 전에 계산 효율성(Computational Efficiency), 추론 지연 시간(Inference Latency), 운영 안정성(Operational Stability)에 대해서도 평가해야 한다.

불균형 이미지 분류(Imbalanced Image Classification)는 궁극적으로 데이터셋 분석(Dataset Analysis), 데이터 균형 조정(Data Balancing), 데이터 증강, 손실 함수 설계(Loss Function Design), 전이 학습, 평가를 통합적으로 접근해야 한다. 어떤 단일 기법도 모든 데이터셋에서 성능 향상을 보장하지는 않는다. 적절한 전략은 불균형의 정도, 시각적 다양성(Visual Diversity), 클래스 간 관계(Class Relationship), 주석 품질, 분류 오류의 상대적인 결과에 따라 달라진다. 신중하게 설계된 CNN 파이프라인은 전체 범주 공간(Complete Category Space)에서 신뢰할 수 있는 성능을 유지하면서 소수 클래스의 인식 능력을 향상시킬 수 있다.

## 09.07 Model Evaluation and Error Analysis [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 평가(Model Evaluation)와 오류 분석(Error Analysis)은 신뢰할 수 있는 합성곱 신경망(Convolutional Neural Network, CNN) 이미지 분류 파이프라인(Image Classification Pipeline)의 필수 구성 요소이다. 학습 정확도(Training Accuracy)와 손실(Training Loss)만으로는 모델이 의미 있는 시각적 표현(Visual Representation)을 학습했는지 또는 이전에 관찰하지 못한 이미지에 일반화할 수 있는지를 확인할 수 없다. 체계적인 평가 과정(Systematic Evaluation Process)은 예측 성능(Predictive Performance), 분류 신뢰성(Classification Reliability), 계산 효율성(Computational Efficiency), 실제 운영 조건에서 발생하는 오분류 특성을 종합적으로 조사한다.

모델 평가의 주요 목적은 학습된 CNN이 매개변수 최적화(Parameter Optimization)에 사용되지 않은 데이터에서 얼마나 효과적으로 동작하는지를 측정하는 것이다. 모델은 학습 정확도가 매우 높더라도 학습 샘플을 암기하거나 관련 없는 시각적 패턴을 학습했기 때문에 새로운 이미지에서 낮은 성능을 보일 수 있다. 따라서 평가는 일반화 능력(Generalization Capability)에 대한 근거를 제공하며, 모델이 의도된 응용 분야에 적합한지를 판단하는 데 도움을 준다.

신뢰할 수 있는 평가 작업 흐름(Evaluation Workflow)은 논리적으로 분리된 세 가지 데이터셋을 필요로 한다. 학습 데이터셋(Training Dataset)은 매개변수 최적화를 지원하고, 검증 데이터셋(Validation Dataset)은 하이퍼파라미터 선택과 체크포인트 결정을 지원하며, 테스트 데이터셋(Test Dataset)은 최종 성능을 독립적으로 추정하는 데 사용된다. 이러한 분리는 정보 누출(Information Leakage)을 방지하고 테스트 성능을 반복적으로 확인하면서 발생할 수 있는 낙관적인 편향 결과를 줄인다.

검증 데이터셋은 개발 전반에 걸쳐 모델 동작의 변화를 모니터링하는 데 사용해야 한다. 분류 정확도(Classification Accuracy), 손실(Loss), 정밀도(Precision), 재현율(Recall) 및 기타 관련 지표는 아키텍처 수정이나 학습 전략이 일반화 성능을 향상시키는지를 보여줄 수 있다. 가장 우수한 성능을 보이는 체크포인트(Best-performing Checkpoint)는 단순히 학습의 마지막 에포크(Epoch)를 사용하는 것이 아니라 사전에 정의된 검증 기준(Validation Criteria)에 따라 선택해야 한다.

모델 아키텍처, 학습 구성, 평가 프로토콜(Evaluation Protocol)이 최종 확정될 때까지 테스트 데이터셋은 독립적으로 유지해야 한다. 테스트 결과를 반복적으로 확인하고 해당 결과를 기반으로 모델을 수정하면 테스트 데이터셋은 점차 또 다른 검증 데이터셋으로 변하게 된다. 이는 최종 평가의 독립성을 약화시키고 실제 환경의 성능을 비현실적으로 추정하게 만들 수 있다.

평가 데이터(Evaluation Data)는 배포 과정에서 예상되는 조건을 대표해야 한다. 이미지 해상도, 조명, 카메라 특성, 객체 방향, 배경, 환경 조건의 차이는 분류 성능에 상당한 영향을 미칠 수 있다. 테스트 데이터셋이 통제된 실험실 이미지로만 구성되어 있는데 실제 배포는 산업 환경에서 이루어진다면, 평가 결과는 실제 운영 동작을 정확하게 반영하지 못할 수 있다.

이미지 분류 정확도(Image Classification Accuracy)는 가장 기본적인 평가 지표이다. 이는 예측 범주(Predicted Category)가 실제 정답 레이블(Ground-truth Label)과 일치하는 이미지의 비율을 측정한다. 정확도는 해석하기 쉽지만 모델이 어떤 유형의 오류를 발생시키는지는 설명하지 못한다. 또한 데이터셋에 심각한 클래스 불균형(Class Imbalance)이 존재하면 빈번하게 등장하는 범주가 전체 결과를 지배할 수 있으므로 오해를 유발할 수 있다.

정밀도(Precision)는 특정 범주에 대해 양성으로 예측한 결과 중 실제로 올바른 예측의 비율을 측정한다. 높은 정밀도는 모델이 상대적으로 적은 거짓 양성(False-positive) 예측을 생성한다는 것을 의미한다. 이 지표는 불필요한 경보, 잘못된 제품 불량 판정, 허위 결함 보고가 상당한 운영 비용을 발생시키는 응용 분야에서 특히 중요하다.

재현율(Recall)은 실제 양성 샘플 중 모델이 성공적으로 식별한 비율을 측정한다. 높은 재현율은 상대적으로 적은 양성 샘플을 놓친다는 것을 의미한다. 재현율은 미탐지된 비정상 상태가 심각한 결과를 초래할 수 있는 의료 검사, 산업 결함 검사, 안전 관련 인식 시스템에서 특히 중요하다.

F1 점수(F1-score)는 정밀도와 재현율의 조화평균(Harmonic Mean)을 통해 두 지표를 결합한다. 이는 거짓 양성과 거짓 음성(False-negative)이 모두 중요한 상황에서 균형 잡힌 평가 결과를 제공한다. 그러나 정밀도와 재현율의 상대적 중요도는 응용 분야에 따라 달라진다. 일부 산업 검사 시스템에서는 중요한 결함을 놓치는 것이 정상 제품을 잘못 거부하는 것보다 비용이 더 클 수 있으므로 재현율이 특히 중요한 평가 기준이 된다.

다중 클래스 분류(Multi-class Classification)에서는 정밀도, 재현율, F1 점수를 각 범주별로 독립적으로 계산할 수 있다. 매크로 평균(Macro Averaging)은 샘플 수와 관계없이 모든 범주에 동일한 중요도를 부여한다. 마이크로 평균(Micro Averaging)은 지표를 계산하기 전에 모든 범주의 분류 결과를 통합한다. 가중 평균(Weighted Averaging)은 범주별 빈도를 고려하므로 전체 데이터셋에서 각 클래스가 차지하는 비중을 반영한다.

Top-1 정확도(Top-1 Accuracy)는 가장 높은 점수를 가진 예측 범주가 정답과 일치하는지를 측정한다. Top-5 정확도(Top-5 Accuracy)는 정답 범주가 가장 높은 점수를 가진 다섯 개의 예측 범주 안에 포함되는지를 측정한다. 이러한 지표는 ImageNet과 같은 대규모 이미지 분류 벤치마크(Image Classification Benchmark)에서 널리 사용된다. Top-5 정확도는 여러 범주가 유사한 시각적 특성이나 의미론적 관계를 가질 때 추가적인 정보를 제공한다.

혼동 행렬(Confusion Matrix)은 분류 오류를 이해하는 데 가장 유용한 도구 중 하나이다. 실제 범주와 예측 범주를 비교하고 각 조합이 얼마나 자주 발생하는지를 기록한다. 올바른 예측은 대각선에 표시되며, 대각선 이외의 값은 오분류(Misclassification)를 나타낸다. 이러한 값을 조사하면 모델이 지속적으로 혼동하는 범주를 식별할 수 있으며, 더욱 심층적인 오류 분석을 시작할 수 있다.

정규화된 혼동 행렬(Normalized Confusion Matrix)은 분류 결과를 원시 샘플 수가 아닌 비율로 표현한다. 이는 범주별 샘플 빈도가 크게 다른 경우 비교를 더욱 쉽게 만든다. 일반적으로 행 정규화(Row Normalization)는 실제 샘플이 예측 범주 전체에 어떻게 분포되는지를 보여주며, 열 정규화(Column Normalization)는 특정 범주로 예측된 결과가 어떤 실제 범주들로 구성되는지를 조사하는 데 도움이 된다.

클래스별 평가(Per-class Evaluation)는 전체 평가 지표가 개별 범주의 약점을 숨길 수 있기 때문에 중요하다. 모델은 전체 정확도가 높더라도 시각적으로 어려운 범주나 충분히 표현되지 않은 클래스에서 낮은 성능을 보일 수 있다. 클래스별 정밀도, 재현율, F1 점수, 지원 샘플 수(Support)를 보고하면 분류 성능을 더욱 완전하게 이해할 수 있으며, 추가적인 학습 데이터나 아키텍처 개선이 필요한 범주를 식별할 수 있다.

오류 분석(Error Analysis)은 단순히 오분류의 수를 계산하는 것이 아니라 잘못된 예측이 발생하는 이유를 조사한다. 오분류는 불충분한 학습 샘플, 모호한 시각적 특성, 잘못된 주석, 낮은 이미지 해상도, 객체 가림(Occlusion), 조명 변화, 배경 간섭, 불충분한 모델 용량(Model Capacity)으로 인해 발생할 수 있다. 근본적인 원인을 이해해야 데이터 개선, 전처리 변경, 아키텍처 수정, 최적화 조정 중 어떤 대응이 적절한지 결정할 수 있다.

실제적인 오류 분석 과정은 오분류된 이미지와 함께 실제 정답 레이블, 예측 레이블, 신뢰도 점수(Confidence Score), 관련 메타데이터(Metadata)를 수집하는 것에서 시작한다. 이후 이러한 샘플을 오류 유형, 범주, 이미지 획득 환경, 이미지 품질 및 기타 의미 있는 특성에 따라 그룹화할 수 있다. 각 그룹의 대표 사례를 조사하면 전체 평가 지표만으로는 확인할 수 없는 체계적인 약점을 발견할 수 있다.

거짓 양성 오류(False-positive Error)는 이미지에 존재하지 않는 범주를 모델이 예측하는 경우 발생한다. 이러한 오류는 특정 클래스에 대해 학습된 특징과 유사한 관련 없는 시각적 패턴으로 인해 발생할 수 있다. 예를 들어, 균열(Crack)을 인식하도록 학습된 CNN이 그림자, 긁힘, 표면 반사를 균열로 잘못 식별할 수 있다. 이러한 동작은 음성 샘플(Negative Sample)이 충분하지 않거나 지역적인 시각 패턴(Local Visual Pattern)에 과도하게 의존하고 있음을 나타낼 수 있다.

거짓 음성 오류(False-negative Error)는 실제로 존재하는 범주를 모델이 인식하지 못할 때 발생한다. 작은 객체, 부분적으로 가려진 영역, 낮은 대비의 결함, 비정상적인 방향, 익숙하지 않은 시각적 조건은 이러한 실패의 원인이 될 수 있다. 산업 검사에서는 불량 제품이 검출되지 않은 채 품질 관리 과정을 통과할 수 있으므로 거짓 음성이 특히 중요하다.

시각적으로 유사한 범주 사이의 혼동은 특별한 주의가 필요하다. 두 클래스는 유사한 형태, 질감, 색상 또는 구조적 특성을 공유할 수 있다. 따라서 모델은 광범위한 시각적 그룹을 구별하는 표현은 학습하더라도 세부적인 분류에 필요한 미묘한 차이를 포착하지 못할 수 있다. 대표 샘플의 추가 확보, 높은 입력 해상도, 개선된 특징 추출(Feature Extraction), 더욱 판별적인 학습 목적 함수(Discriminative Training Objective)가 이러한 문제를 해결하는 데 도움이 될 수 있다.

이미지 품질 분석(Image Quality Analysis)은 분류 실패가 이미지 획득 조건과 관련되어 있는지를 보여줄 수 있다. 모션 블러(Motion Blur), 센서 노이즈(Sensor Noise), 압축 아티팩트(Compression Artifact), 초점 불량, 과다 노출(Overexposure), 저노출(Underexposure), 일관되지 않은 화이트 밸런스(White Balance)는 CNN이 활용할 수 있는 정보를 감소시킨다. 특정 이미지 품질 문제를 가진 샘플에서 오류가 집중된다면 모델 복잡도를 증가시키는 것보다 카메라 구성, 조명, 이미지 획득, 전처리를 개선하는 것이 더욱 효과적일 수 있다.

배경 의존성(Background Dependence)은 분류 오류의 또 다른 중요한 원인이다. CNN은 대상 객체의 정의적 특성을 학습하는 대신 반복적으로 등장하는 배경 패턴을 특정 범주와 연관시킬 수 있다. 이로 인해 학습 및 테스트 배경이 유사한 경우에는 높은 평가 정확도를 보이지만 익숙하지 않은 환경에서는 성능이 저하될 수 있다. 배경 다양성 확보, 객체 중심 자르기(Object-centered Cropping), 통제된 데이터 증강, 외부 검증(External Validation)은 이러한 의존성을 식별하고 줄이는 데 도움이 된다.

Grad-CAM은 CNN의 예측에 영향을 미치는 이미지 영역을 조사하는 실용적인 방법을 제공한다. 특정 클래스에 대한 활성화 맵(Class-specific Activation Map)을 생성하여 어떤 공간 영역(Spatial Region)이 선택된 예측에 가장 크게 기여하는지를 보여준다. 이러한 영역을 실제 객체 또는 결함의 위치와 비교하면 엔지니어는 모델이 의미 있는 시각적 증거에 집중하는지 또는 관련 없는 배경 정보에 의존하는지를 조사할 수 있다.

다른 해석 가능성 기법(Interpretability Technique)은 상호 보완적인 정보를 제공할 수 있다. 가림 민감도(Occlusion Sensitivity)는 선택된 이미지 영역을 가렸을 때 예측이 어떻게 변화하는지를 평가한다. 특징 시각화(Feature Visualization)는 특정 채널이나 필터를 활성화하는 패턴을 조사한다. 돌출도 기법(Saliency Method)은 입력 픽셀이 모델 출력에 미치는 영향을 추정한다. 이러한 접근 방식이 모델 내부의 전체 추론 과정을 자동으로 설명하는 것은 아니지만, 의심스러운 의존성을 발견하고 추가 조사를 수행하는 데 도움이 될 수 있다.

신뢰도 분석(Confidence Analysis)은 분류 모델이 잘못된 예측에서도 높은 신뢰도를 생성할 수 있기 때문에 중요하다. 잘못된 범주에 0.99의 확률을 부여하는 모델은 불확실한 예측을 생성하는 모델보다 운영상 더 큰 우려를 초래할 수 있다. 올바른 샘플과 잘못된 샘플의 신뢰도 분포(Confidence Distribution)를 평가하면 모델이 신뢰할 수 있는 예측과 모호할 가능성이 있는 예측을 구분할 수 있는지 판단하는 데 도움이 된다.

확률 보정(Probability Calibration)은 예측 신뢰도가 실제 관찰된 정답 빈도와 일치하는지를 조사한다. 예를 들어, 신뢰도가 약 0.8로 지정된 예측은 유사한 샘플에서 이상적으로 약 80%의 정확도를 보여야 한다. 신뢰도 다이어그램(Reliability Diagram)과 기대 보정 오차(Expected Calibration Error, ECE)를 사용하여 보정 품질을 평가할 수 있다. 온도 스케일링(Temperature Scaling)은 학습된 특징 표현을 수정하지 않고 확률 보정을 개선하는 일반적인 사후 학습(Post-training) 방법이다.

불확실성 추정(Uncertainty Estimation)은 모델이 익숙하지 않거나 모호한 입력을 만났을 때 추가적인 정보를 제공할 수 있다. 예측 불확실성(Predictive Uncertainty)은 데이터 분포에 대한 지식 부족이나 이미지 자체의 본질적인 모호성에서 발생할 수 있다. 딥 앙상블(Deep Ensemble), 몬테카를로 드롭아웃(Monte Carlo Dropout) 및 기타 불확실성 추정 기법은 추가적인 검사나 사람의 개입이 필요한 예측을 식별하는 데 도움이 될 수 있다.

분포 외 평가(Out-of-distribution Evaluation)는 모델이 학습 분포와 상당히 다른 이미지를 입력받았을 때 어떻게 동작하는지를 조사한다. 예를 들어 익숙하지 않은 객체 범주, 새로운 카메라 시스템, 비정상적인 조명 조건, 이전에 관찰하지 못한 환경 배경 등이 이에 해당한다. 일반적인 소프트맥스 분류기(Softmax Classifier)는 이러한 입력에 대해서도 높은 신뢰도의 예측을 생성할 수 있으므로, 신뢰도 기반 거부(Confidence-based Rejection)만으로 미지 클래스 탐지(Unknown-class Detection)의 신뢰성을 보장한다고 가정해서는 안 된다.

강건성 평가(Robustness Evaluation)는 현실적인 변화와 통제된 이미지 교란(Image Perturbation)에서 분류 성능이 안정적으로 유지되는지를 측정한다. 밝기, 대비, 블러, 노이즈, 압축, 이미지 크기의 변화를 적용하여 민감도를 평가할 수 있다. 이러한 테스트는 일반적인 테스트 데이터셋에서는 드러나지 않는 약점을 식별하는 데 도움이 되며, 변화하는 환경에서 동작하는 배포 시스템에 특히 중요하다.

하위 그룹 평가(Subgroup Evaluation)는 데이터셋을 의미 있는 하위 집합으로 나누어 성능을 조사한다. 이미지는 객체 크기, 조명 조건, 카메라 유형, 이미지 획득 위치, 제품 종류 또는 기타 관련 속성에 따라 그룹화할 수 있다. 모델은 전체적으로 우수한 성능을 보이면서도 특정 운영 조건에서는 실패할 수 있다. 하위 그룹 분석은 이러한 국소적인 약점을 식별하고 더욱 정밀한 개선을 지원한다.

평가 과정에서는 데이터 누출(Data Leakage)도 조사해야 한다. 중복 이미지, 거의 동일한 이미지, 서로 겹치는 비디오 프레임, 동일한 이미지 획득 세션에서 생성된 이미지가 학습 및 테스트 데이터셋에 동시에 포함될 수 있다. 이 경우 모델은 학습과 평가 과정에서 매우 유사한 시각 정보를 접하기 때문에 측정된 성능이 인위적으로 높아질 수 있다. 데이터셋 중복 제거(Dataset Deduplication)와 그룹 기반 분할(Group-based Splitting)은 이러한 위험을 줄일 수 있다.

평가는 보고된 지표의 안정성(Stability)도 고려해야 한다. 단일 학습 및 테스트 분할은 특히 데이터셋이 작은 경우 선택된 샘플에 크게 의존하는 결과를 생성할 수 있다. 서로 다른 무작위 시드(Random Seed)를 사용한 반복 실험이나 교차 검증(Cross-validation)은 성능 변동성(Performance Variability)에 관한 정보를 제공할 수 있다. 주요 평가 지표의 평균과 표준편차(Standard Deviation)를 함께 보고하면 측정 결과의 신뢰성을 전달하는 데 도움이 된다.

통계적 신뢰 구간(Statistical Confidence Interval)은 평가 결과에 추가적인 맥락을 제공할 수 있다. 부트스트랩 샘플링(Bootstrap Sampling)은 평가 샘플을 복원 추출(Resampling with Replacement)하여 반복적으로 표본을 구성함으로써 정확도, 정밀도, 재현율 및 기타 지표의 불확실성을 추정할 수 있다. 이러한 구간은 제한된 샘플 수로 인해 발생하는 변동과 실제로 의미 있는 성능 차이를 구별하는 데 도움이 된다. 희귀 범주에서는 충분히 큰 평가 데이터셋을 확보하는 것이 특히 중요하다.

모델 평가는 예측 품질을 넘어 계산 성능(Computational Performance)까지 확장되어야 한다. 매개변수 수(Parameter Count), 부동소수점 연산량(Floating-point Operations), 최대 메모리 사용량(Peak Memory Consumption), 추론 지연 시간(Inference Latency), 처리량(Throughput), 에너지 소비량(Energy Consumption)은 배포 가능성(Deployment Feasibility)에 관한 정보를 제공한다. 정확도가 조금 더 높은 모델이라도 과도한 계산 자원을 요구하거나 실시간 처리 제약을 충족하지 못한다면 적합하지 않을 수 있다.

추론 지연 시간은 의도된 배포 환경을 대표하는 조건에서 측정해야 한다. 고성능 워크스테이션에서 측정한 GPU 성능은 엣지 장치(Edge Device)에서 상당히 다를 수 있다. 배치 크기, 입력 해상도, 전처리 오버헤드(Preprocessing Overhead), 메모리 전송(Memory Transfer), 동시 시스템 작업량(Concurrent System Workload)은 모두 실제 응답 시간에 영향을 미칠 수 있다. 따라서 신경망 자체의 실행 시간만 측정하는 것보다 전체 처리 과정을 포함한 종단 간 측정(End-to-end Measurement)이 더욱 유용하다.

산업 응용 분야에서는 잘못된 판단이 초래하는 결과도 평가에 포함해야 한다. 결함 제품의 잘못된 승인(False Acceptance), 정상 제품의 불필요한 거부(False Rejection), 반복 검사, 생산 중단은 서로 다른 운영 비용을 발생시킬 수 있다. 따라서 분류 임계값(Classification Threshold)은 응용 분야를 고려하지 않고 정확도만 최대화하는 방식이 아니라 각 오류 유형의 상대적 비용에 따라 선택해야 한다.

체크포인트 선택(Checkpoint Selection)은 사전에 정의된 평가 정책(Evaluation Policy)을 따라야 한다. 최적의 체크포인트는 검증 정확도, 매크로 F1 점수, 검증 손실, 도메인 특화 지표(Domain-specific Metric)를 기준으로 선택할 수 있다. 선택 기준은 실제 배포 목적을 반영해야 한다. 이후 이러한 선택 과정이 완료된 다음에만 최종 테스트 평가(Final Test Evaluation)를 수행해야 한다.

종합적인 평가 보고서(Comprehensive Evaluation Report)는 데이터셋 버전, 클래스 분포, 데이터 분할 전략, 전처리 구성, 모델 아키텍처, 학습 매개변수, 체크포인트 선택 기준, 평가 지표를 문서화해야 한다. 또한 중요한 클래스별 결과, 혼동 행렬 분석 결과, 대표적인 오류 사례, 알려진 한계(Known Limitation)를 포함해야 한다. 이러한 문서화는 실험의 재현성을 높이고 엔지니어링 의사결정(Engineering Decision)을 위한 근거를 제공한다.

오류 분석은 단순한 설명 작업에 머무르지 않고 측정 가능한 개선 조치(Measurable Improvement Action)로 이어져야 한다. 소수 클래스 샘플 부족이 실패의 원인이라면 추가적인 데이터 수집이 필요할 수 있다. 이미지 품질의 불일치가 오류를 유발한다면 이미지 획득 절차(Acquisition Procedure)를 개선해야 한다. 시각적으로 유사한 범주가 혼동된다면 더욱 판별적인 특징이나 특화된 손실 함수(Specialized Loss Function)가 적절할 수 있다. 각각의 수정 사항은 통제된 실험(Controlled Experiment)을 통해 평가해야 한다.

모델 평가와 오류 분석은 궁극적으로 CNN이 학습 환경을 넘어 신뢰할 수 있는지를 확립한다. 정량적 평가 지표, 시각적 검사, 신뢰도 분석, 강건성 테스트, 하위 그룹 평가, 계산 성능 분석을 결합하면 엔지니어는 분류 모델의 강점과 한계를 모두 이해할 수 있다. 이러한 체계적인 과정은 지속적인 개선(Continuous Improvement)을 지원하며, 이미지 분류 시스템을 실험적 개발 단계에서 신뢰할 수 있는 실제 응용 시스템으로 전환하는 데 필요한 근거를 제공한다.
