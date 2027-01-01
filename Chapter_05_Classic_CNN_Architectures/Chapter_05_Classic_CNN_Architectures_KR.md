**Volume 20. Convolutional Neural Networks**

# 05. Classic CNN Architectures

## 05.00 Architecture Evolution Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처의 발전은 수작업으로 설계된 특징 추출(Manually Engineered Feature Extraction)에서 계층적 표현 학습(Hierarchical Representation Learning)으로 전환되는 컴퓨터 비전(Computer Vision)의 근본적인 변화를 의미한다. 초기 CNN은 합성곱(Convolution), 매개변수 공유(Parameter Sharing), 서브샘플링(Subsampling)을 통해 이미지 데이터에서 공간적 패턴(Spatial Pattern)을 직접 학습할 수 있음을 입증하였다. 이후의 아키텍처들은 이러한 원리를 확장하여 점차 복잡해지는 시각 인식 문제(Visual Recognition Problem)를 해결하였다.

전통적인 컴퓨터 비전 시스템(Traditional Computer Vision System)은 에지 검출기(Edge Detector), 텍스처 기술자(Texture Descriptor), 색상 히스토그램(Color Histogram), 지역 특징 표현(Local Feature Representation)과 같은 수작업 특징(Handcrafted Feature)에 크게 의존하였다. 이러한 기법들은 명확하게 정의된 작업에서는 효과적이었지만, 성능은 도메인 지식(Domain Knowledge)과 정교하게 설계된 처리 파이프라인(Processing Pipeline)에 의존하였다. CNN 아키텍처는 종단 간 학습(End-to-End Learning)을 통해 특징 추출(Feature Extraction)과 예측(Prediction)을 공동으로 최적화하는 대안적 접근 방식을 도입하였다.

CNN의 아키텍처 발전(Architectural Evolution)은 네트워크 깊이(Network Depth), 채널 너비(Channel Width), 수용 영역(Receptive Field), 연결성(Connectivity), 연산 효율성(Computational Efficiency), 최적화 안정성(Optimization Stability) 등 상호 연결된 여러 차원을 통해 이해할 수 있다. 각 세대는 이전 모델에서 발견된 한계를 극복하기 위한 구조적 혁신(Structural Innovation)을 도입하였다. 따라서 이러한 발전은 단순한 네트워크 크기의 증가가 아니라 시각 정보(Visual Information)를 표현하고 처리하는 방식의 지속적인 개선 과정이었다.

초기의 대표적인 CNN 아키텍처 중 하나는 LeNet이며, 특히 1998년에 손글씨 숫자 인식(Handwritten Digit Recognition)을 위해 소개된 LeNet-5가 중요하다. LeNet은 합성곱 계층(Convolutional Layer), 학습 가능한 서브샘플링 계층(Trainable Subsampling Layer), 분류 계층(Classification Layer)을 하나의 통합된 아키텍처로 구성하였다. 비교적 간결한 구조를 통해 이미지에 직접 적용되는 완전 연결 신경망(Fully Connected Neural Network)보다 훨씬 적은 매개변수(Parameter)를 유지하면서 공간적 특징(Spatial Feature)을 자동으로 학습할 수 있음을 입증하였다.

LeNet은 계층적 특징 추출(Hierarchical Feature Extraction)의 개념을 확립하였다. 초기 합성곱 계층은 에지(Edge)와 지역적 밝기 변화(Local Intensity Variation)와 같은 단순한 시각적 패턴을 학습하고, 이후 계층은 이러한 패턴을 결합하여 더욱 복잡한 형태(Complex Shape)를 구성하였다. 공간적 서브샘플링(Spatial Subsampling)은 특징 맵(Feature Map)의 해상도를 점진적으로 감소시키면서 작은 위치 변화에 대한 허용성(Tolerance)을 향상시켰다. 이러한 원리는 이후 CNN 아키텍처의 핵심 구성 요소가 되었다.

LeNet의 성공에도 불구하고, 해당 아키텍처는 주로 상대적으로 작은 회색조 이미지(Grayscale Image)와 제한된 분류 범주(Classification Category)를 처리하도록 설계되었다. 유사한 아키텍처를 대규모 자연 이미지(Large-Scale Natural Image)에 적용하는 과정에서는 연산 복잡도(Computational Complexity), 학습 데이터 요구사항(Training Data Requirement), 최적화(Optimization)와 관련된 문제가 발생하였다. 이후 약 10년 동안 제한적인 하드웨어 성능과 부족한 레이블 데이터셋(Labeled Dataset)은 심층 합성곱 신경망(Deep Convolutional Neural Network)의 실질적인 확장을 제한하였다.

2012년 AlexNet이 ImageNet 대규모 시각 인식 대회(ImageNet Large Scale Visual Recognition Challenge, ILSVRC)에서 상당한 성능 향상을 달성하면서 중요한 전환점이 마련되었다. AlexNet은 다섯 개의 합성곱 계층과 세 개의 완전 연결 계층(Fully Connected Layer)으로 구성되었으며, 더욱 깊은 CNN이 대규모 이미지 데이터셋에서 효과적인 표현(Representation)을 학습할 수 있음을 입증하였다. 이러한 성공은 GPU 가속 학습(GPU-Accelerated Training), 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수, 드롭아웃(Dropout), 데이터 증강(Data Augmentation)에 의해 뒷받침되었다.

AlexNet은 아키텍처 설계(Architecture Design)와 효과적인 학습 전략(Training Strategy)을 결합하는 것의 중요성도 입증하였다. 정류 선형 유닛은 포화 활성화 함수(Saturating Activation Function)와 비교하여 기울기 전파(Gradient Propagation)를 개선하였으며, 드롭아웃은 완전 연결 계층에서 발생하는 과적합(Overfitting)을 감소시켰다. GPU 가속(GPU Acceleration)은 높은 연산량을 요구하는 합성곱 연산을 효율적으로 수행할 수 있도록 하였으며, 대규모 딥러닝 연구(Large-Scale Deep Learning Research)의 실질적인 기반을 확립하였다.

AlexNet에 이어 2014년에 등장한 VGGNet은 네트워크 깊이를 증가시키기 위한 더욱 체계적인 접근 방식을 도입하였다. VGGNet은 아키텍처 전반에서 상대적으로 큰 합성곱 커널(Convolutional Kernel)을 사용하는 대신, 주로 반복적인 3 × 3 합성곱 계층을 사용하였다. 작은 합성곱 커널을 여러 층으로 쌓는 방식은 유효 수용 영역(Effective Receptive Field)을 확장하는 동시에 연속적인 처리 단계 사이에 추가적인 비선형 변환(Nonlinear Transformation)을 도입할 수 있도록 하였다.

VGGNet은 아키텍처의 단순성(Architectural Simplicity)과 일관된 설계 패턴(Design Pattern)이 강력한 시각적 표현(Visual Representation)을 생성할 수 있음을 입증하였다. 합성곱 블록(Convolutional Block)의 순차적 배열(Sequential Arrangement)은 아키텍처를 비교적 쉽게 이해하고 구현하며 수정할 수 있도록 하였다. 그러나 특히 완전 연결 분류 계층(Fully Connected Classification Layer)에 집중된 많은 매개변수와 높은 연산 요구사항은 자원이 제한된 환경(Resource-Constrained Environment)에서의 활용 가능성을 제한하였다.

2014년에 함께 소개된 GoogLeNet은 연산 효율성(Computational Efficiency)과 다중 스케일 특징 추출(Multi-Scale Feature Extraction)의 관점에서 아키텍처 개선에 접근하였다. 인셉션 모듈(Inception Module)은 서로 다른 크기의 합성곱 커널과 풀링 연산(Pooling Operation)을 포함하는 병렬 분기(Parallel Branch)를 통해 입력 특징 맵을 처리하였다. 생성된 특징 맵은 채널 차원(Channel Dimension)을 따라 연결(Concatenation)되었으며, 이를 통해 다양한 공간적 스케일(Spatial Scale)의 시각적 패턴을 동시에 추출할 수 있었다.

GoogLeNet의 중요한 혁신 중 하나는 채널 변환(Channel Transformation)과 차원 축소(Dimensionality Reduction)를 위해 1 × 1 합성곱을 광범위하게 활용한 것이다. 이러한 연산은 채널 간 특징 상호작용(Cross-Channel Feature Interaction)의 가능성을 유지하면서 후속 합성곱 연산의 계산 비용(Computational Cost)을 감소시켰다. 또한 GoogLeNet은 출력부에 전역 평균 풀링(Global Average Pooling, GAP)을 적용하여 대규모 완전 연결 분류 계층에 대한 의존도를 크게 감소시켰다.

CNN 아키텍처가 더욱 깊어지면서 연구자들은 단순히 계층을 추가하는 것만으로는 해결할 수 없는 최적화 문제(Optimization Problem)에 직면하였다. 매우 깊은 기존 신경망은 때때로 상대적으로 얕은 신경망보다 높은 학습 오차(Training Error)를 나타냈으며, 이러한 현상을 성능 저하 문제(Degradation Problem)라고 한다. 이는 기본 아키텍처의 최적화가 어려운 경우 표현 용량(Representational Capacity)의 증가가 반드시 학습 성능(Learning Performance)의 향상으로 이어지지는 않는다는 사실을 보여주었다.

ResNet은 2015년에 잔차 학습(Residual Learning)과 지름길 연결(Shortcut Connection)을 통해 이러한 문제를 해결하였다. 잔차 블록(Residual Block)은 여러 계층이 완전한 변환(Complete Transformation)을 직접 학습하도록 요구하는 대신, 입력 표현(Input Representation)에 대한 변화량을 학습하도록 설계되었다. 항등 지름길 연결(Identity Shortcut)은 정보와 기울기가 전달될 수 있는 대체 경로(Alternative Pathway)를 제공하여 훨씬 깊은 합성곱 신경망을 더욱 효과적으로 학습할 수 있도록 하였다.

잔차 연결(Residual Connection)의 도입은 CNN 아키텍처의 근본적인 구성 방식을 변화시켰다. 신경망은 독립적인 계층의 단순한 순차적 배열이 아니라 재사용 가능한 연산 블록(Reusable Computational Block)을 중심으로 구성되기 시작하였다. 잔차 학습은 50개, 101개 또는 152개의 계층으로 구성된 아키텍처가 우수한 인식 성능(Recognition Performance)을 달성할 수 있도록 하였으며, 이후 컴퓨터 비전을 넘어 다양한 신경망 계열(Neural Network Family)에 영향을 미치는 구조적 원리(Structural Principle)를 확립하였다.

DenseNet은 계층 사이에 밀집 연결(Dense Connection)을 도입함으로써 특징 연결성(Feature Connectivity)의 개념을 확장하였다. 밀집 블록(Dense Block) 내부에서 각 계층은 해당 블록 내의 모든 이전 계층에서 생성된 특징 맵을 연결한 결과를 입력으로 전달받았다. 이러한 구조는 특징 재사용(Feature Reuse)을 촉진하고 기울기 전파를 강화하였으며, 개별 계층이 이미 추출된 정보를 반복적으로 재구성해야 하는 필요성을 감소시켰다.

DenseNet은 효과적인 매개변수 활용(Parameter Utilization)을 입증하였지만, 밀집 연결은 활성화 메모리(Activation Memory), 특징 연결(Feature Concatenation), 연산 구현(Computational Implementation)과 관련된 추가적인 고려사항을 발생시켰다. 이러한 아키텍처는 매개변수 효율성(Parameter Efficiency)과 실행 시간 효율성(Runtime Efficiency)이 반드시 동일하지는 않음을 보여주었다. 따라서 CNN 아키텍처를 평가할 때는 수학적 복잡도(Mathematical Complexity)와 대상 하드웨어(Target Hardware)에서 연산이 실제로 수행되는 특성을 함께 고려해야 한다.

임베디드 시스템(Embedded System)과 모바일 장치(Mobile Device)에서 CNN의 활용이 증가하면서 아키텍처 발전의 또 다른 방향이 등장하였다. 2016년에 소개된 SqueezeNet은 압축 계층(Squeeze Layer)과 확장 계층(Expand Layer)으로 구성된 간결한 파이어 모듈(Fire Module)을 통해 매개변수 수를 감소시키는 데 중점을 두었다. SqueezeNet은 1 × 1 합성곱과 3 × 3 합성곱을 전략적으로 결합함으로써 훨씬 적은 매개변수로 AlexNet과 유사한 분류 정확도(Classification Accuracy)를 달성하였다.

2017년에 소개된 MobileNet v1은 깊이별 분리 합성곱(Depthwise Separable Convolution)을 통해 연산 효율성을 강조하였다. 이러한 연산은 기존 합성곱(Standard Convolution)을 입력 채널별 독립적인 공간 처리를 수행하는 깊이별 합성곱(Depthwise Convolution)과 채널 통합(Channel Integration)을 수행하는 점별 합성곱(Pointwise Convolution)으로 분해하였다. 이를 통해 산술 연산(Arithmetic Operation)과 매개변수 수를 감소시켜 제한된 처리 성능과 메모리 용량을 가진 장치에서도 CNN을 배포(Deployment)할 수 있도록 하였다.

MobileNet v1은 추가적으로 너비 승수(Width Multiplier)와 해상도 승수(Resolution Multiplier)를 도입하여 응용 분야의 제약 조건(Application Constraint)에 따라 연산 요구사항을 조정할 수 있도록 하였다. 이러한 메커니즘은 모델 아키텍처(Model Architecture), 입력 해상도(Input Resolution), 추론 지연 시간(Inference Latency), 인식 정확도(Recognition Accuracy) 사이의 실질적인 관계를 확립하였다. 이에 따라 CNN 설계는 고정된 아키텍처를 개발하는 방식에서 다양한 하드웨어 환경에 적합한 조정 가능한 모델 계열(Adaptable Model Family)을 구성하는 방식으로 발전하였다.

이러한 아키텍처 세대 전반에 걸쳐 몇 가지 공통적인 설계 원리(Design Principle)가 점차 명확해졌다. 작은 합성곱 커널은 더욱 깊은 비선형 처리(Nonlinear Processing)를 지원하였으며, 채널 변환은 연산 효율성을 개선하였다. 병렬 분기는 다중 스케일 표현(Multi-Scale Representation)을 가능하게 하였고, 지름길 연결은 정보 전파(Information Propagation)를 강화하였다. 각각의 원리는 서로 다른 한계를 해결하는 동시에 더욱 효과적이고 확장 가능한 시각 학습 시스템(Scalable Visual Learning System)의 발전에 기여하였다.

아키텍처를 비교할 때는 매개변수 수(Parameter Count)와 연산 비용(Computational Cost)을 구분해야 한다. 상대적으로 적은 매개변수를 가진 모델도 대규모 특징 맵을 처리할 때 상당한 연산량을 요구할 수 있다. 마찬가지로 부동소수점 연산 수(Floating-Point Operations, FLOPs)가 적은 신경망도 메모리 접근 오버헤드(Memory Access Overhead), 비효율적인 연산자 구현(Operator Implementation), 제한적인 하드웨어 활용률(Hardware Utilization)로 인해 더 높은 추론 지연 시간을 나타낼 수 있다. 따라서 실질적인 효율성은 직접적인 측정(Direct Measurement)을 통해 평가해야 한다.

고전적인 CNN 아키텍처(Classic CNN Architecture)는 전이 가능한 시각적 표현(Transferable Visual Representation)의 개념도 확립하였다. 대규모 이미지 데이터셋에서 사전 학습(Pretraining)된 신경망은 분류 계층을 교체하거나 선택된 구성 요소를 미세 조정(Fine-Tuning)함으로써 특화된 응용 분야에 적용될 수 있다. 이러한 능력은 학습 데이터 요구량과 개발 비용(Development Cost)을 감소시키는 동시에 의료 영상(Medical Imaging), 제조 검사(Manufacturing Inspection), 로보틱스(Robotics) 및 기타 특화된 컴퓨터 비전 분야로 CNN의 활용 범위를 확장하였다.

CNN 아키텍처의 발전을 새로운 모델이 이전 모델을 대체하는 엄격한 선형적 과정(Linear Process)으로 해석해서는 안 된다. LeNet은 교육 목적과 단순한 인식 작업에서 여전히 가치가 있으며, VGGNet은 구조가 명확한 순차적 기준 모델(Sequential Baseline)을 제공한다. ResNet은 다양한 응용 분야에서 활용할 수 있는 범용 백본(Versatile Backbone)을 제공하며, MobileNet은 연산 자원이 제한된 환경에서 효과적인 출발점을 제공한다. 따라서 아키텍처 선택(Architecture Selection)은 운영 요구사항(Operational Requirement)에 따라 달라진다.

이러한 고전적인 아키텍처들은 EfficientNet, MobileNet v2 및 v3, ResNeXt, RegNet, ConvNeXt와 같은 현대적 백본(Modern Backbone)의 기술적 기반(Technical Foundation)도 확립하였다. 현대적인 설계는 체계적인 스케일링(Systematic Scaling), 개선된 연산 블록(Computational Block), 최적화된 채널 구성(Optimized Channel Configuration), 정교해진 학습 방법(Training Method)을 통해 이전의 혁신을 확장한다. 따라서 고전적인 CNN에 대한 이해는 현대적인 아키텍처 발전의 배경과 설계 동기(Design Motivation)를 해석하기 위한 필수적인 기반을 제공한다.

궁극적으로 LeNet에서 MobileNet에 이르는 발전은 기본적인 계층적 특징 학습(Hierarchical Feature Learning)에서 아키텍처 인식형(Architecture-Aware) 및 하드웨어 인식형(Hardware-Aware) AI 엔지니어링으로의 광범위한 전환을 반영한다. 이제 목표는 단순히 분류 정확도를 최대화하는 것에 국한되지 않으며, 표현 품질(Representation Quality), 최적화 안정성(Optimization Stability), 연산 비용(Computational Cost), 메모리 소비량(Memory Consumption), 배포 실현 가능성(Deployment Feasibility) 사이의 균형을 확보하는 것을 포함한다. 이러한 고려사항은 효과적인 CNN 아키텍처 선택과 실제 환경의 컴퓨터 비전 시스템 설계(Real-World Computer Vision System Design)를 위한 핵심 기반을 형성한다.

## 05.01 LeNet [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

LeNet은 자동화된 시각 인식(Automated Visual Recognition)을 위해 개발된 초기의 대표적인 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처 중 하나이다. 가장 널리 알려진 버전인 LeNet-5는 1998년 Yann LeCun과 그의 동료들에 의해 손글씨 문자 및 숫자 인식(Handwritten Character and Digit Recognition)을 목적으로 소개되었다. 이 아키텍처는 신경망이 수작업으로 설계된 특징 추출 기법(Manually Designed Feature Extraction Technique)에 전적으로 의존하지 않고 이미지 데이터에서 의미 있는 공간적 표현(Spatial Representation)을 직접 학습할 수 있음을 입증하였다.

LeNet의 개발은 손글씨 숫자 인식(Handwritten Digit Recognition), 우편번호 식별(Postal Code Identification), 자동화된 문서 처리(Automated Document Processing)와 관련된 실질적인 문제에서 시작되었다. 전통적인 인식 시스템(Traditional Recognition System)은 손글씨 문자를 구분하기 위해 정교하게 설계된 특징과 분류 알고리즘(Classification Algorithm)을 필요로 하였다. 그러나 필기 스타일(Handwriting Style), 획의 두께(Stroke Thickness), 문자의 위치(Character Position), 방향(Orientation)의 변화는 보편적으로 효과적인 수작업 표현(Handcrafted Representation)을 구성하기 어렵게 만들었다.

LeNet은 지도 학습(Supervised Learning)을 통해 특징 추출(Feature Extraction)과 분류(Classification)를 공동으로 최적화하는 통합 학습 아키텍처(Integrated Learning Architecture)를 도입하였다. 이미지 처리(Image Processing)와 패턴 인식(Pattern Recognition)을 분리하는 대신, 신경망은 레이블이 지정된 학습 샘플(Labeled Training Example)에서 합성곱 필터(Convolutional Filter)와 분류 매개변수(Classification Parameter)를 직접 학습하였다. 이러한 종단 간 학습(End-to-End Learning) 접근 방식은 이후 딥러닝(Deep Learning)과 컴퓨터 비전(Computer Vision)의 발전을 위한 중요한 기반을 확립하였다.

LeNet의 기본 설계는 지역 수용 영역(Local Receptive Field), 매개변수 공유(Parameter Sharing), 공간적 서브샘플링(Spatial Subsampling), 계층적 특징 추출(Hierarchical Feature Extraction)을 결합한다. 지역 수용 영역은 뉴런(Neuron)이 전체 이미지가 아닌 제한된 공간 영역(Spatial Region)을 처리할 수 있도록 한다. 매개변수 공유는 동일한 합성곱 필터가 이미지의 다양한 위치에서 작동할 수 있도록 하며, 반복적으로 나타나는 시각적 패턴(Visual Pattern)에 대한 민감도(Sensitivity)를 유지하면서 학습 가능한 매개변수(Trainable Parameter)의 수를 감소시킨다.

기존 LeNet-5 아키텍처는 32 × 32 픽셀의 공간 해상도(Spatial Resolution)를 가진 회색조 이미지(Grayscale Image)를 입력으로 전달받는다. 일반적으로 28 × 28 픽셀의 이미지로 구성된 MNIST와 같은 데이터셋(Dataset)의 손글씨 숫자는 패딩(Padding)을 적용하여 이러한 입력 해상도(Input Resolution)에 맞출 수 있다. 단일 채널 입력 표현(Single-Channel Input Representation)은 색상 정보(Color Information)보다 밝기 패턴(Intensity Pattern)과 문자 형태(Character Shape)가 더욱 중요한 초기 응용 분야의 요구사항을 반영한다.

일반적으로 C1으로 지정되는 첫 번째 합성곱 계층(Convolutional Layer)은 5 × 5 픽셀의 공간적 크기를 가진 여섯 개의 합성곱 필터를 적용한다. 스트라이드(Stride)를 1로 설정하고 공간적 패딩(Spatial Padding)을 적용하지 않으면, 32 × 32 입력 이미지는 28 × 28 크기의 여섯 개 특징 맵(Feature Map)으로 변환된다. 각각의 필터는 서로 다른 공간적 응답(Spatial Response)을 학습하여 신경망이 에지(Edge), 획(Stroke), 곡선(Curve), 지역적 밝기 변화(Local Intensity Transition)와 같은 기본적인 패턴을 식별할 수 있도록 한다.

첫 번째 합성곱 계층에 이어 S2 서브샘플링 계층(Subsampling Layer)은 각 특징 맵의 공간적 차원(Spatial Dimension)을 28 × 28에서 14 × 14로 감소시킨다. 기존 아키텍처는 지역 평균 연산(Local Averaging)을 학습 가능한 스케일링 매개변수(Trainable Scaling Parameter) 및 편향 매개변수(Bias Parameter)와 결합한 후 비선형 활성화 함수(Nonlinear Activation Function)를 적용한다. 이러한 연산은 손글씨 문자의 작은 위치 변화(Positional Variation)에 대한 허용성(Tolerance)을 향상시키는 동시에 연산 요구사항(Computational Requirement)을 감소시킨다.

C3로 지정되는 두 번째 합성곱 계층은 5 × 5 합성곱 커널(Convolutional Kernel)을 사용하여 10 × 10의 공간적 차원을 가진 열여섯 개의 특징 맵을 생성한다. 현대의 많은 합성곱 계층과 달리 기존 C3 계층은 입력 특징 맵(Input Feature Map)과 출력 특징 맵(Output Feature Map) 사이에 부분 연결성(Partial Connectivity)을 적용한다. 이러한 설계는 매개변수 요구량(Parameter Requirement)을 감소시키고 서로 다른 출력 채널(Output Channel)이 이전에 추출된 시각적 특징의 상호 보완적인 조합(Complementary Combination)을 학습하도록 유도한다.

C3 계층은 합성곱 표현 학습(Convolutional Representation Learning)의 계층적 특성(Hierarchical Nature)을 보여준다. 첫 번째 합성곱 계층이 주로 기본적인 시각 구조(Elementary Visual Structure)에 반응하는 반면, 두 번째 합성곱 계층은 이러한 응답을 결합하여 더욱 복잡한 패턴(Complex Pattern)을 구성한다. 이러한 패턴에는 교차점(Intersection), 곡선 구간(Curved Segment), 연결된 획(Connected Stroke), 서로 다른 손글씨 숫자 범주(Handwritten Digit Category)를 구분하는 데 기여하는 구조적 구성 요소(Structural Component) 등이 포함될 수 있다.

이후의 S4 서브샘플링 계층은 열여섯 개 특징 맵의 공간적 차원을 10 × 10에서 5 × 5로 감소시킨다. 이러한 추가적인 축소(Reduction)는 인식에 필요한 정보를 유지하면서 공간적 표현(Spatial Representation)을 더욱 압축한다. 합성곱 연산(Convolution Operation)과 서브샘플링 연산(Subsampling Operation)을 교대로 적용함으로써 LeNet은 원시 픽셀 밝기값(Raw Pixel Intensity)을 점차 추상적인 시각 정보(Abstract Visual Information)를 포함하는 압축된 표현(Compact Representation)으로 변환한다.

C5 계층은 S4에서 생성된 열여섯 개의 특징 맵에 걸쳐 작동하는 120개의 합성곱 필터로 구성된다. 각각의 필터는 5 × 5의 공간적 크기를 가지며, 이전 특징 맵에 적용되었을 때 1 × 1 크기의 출력을 생성한다. 합성곱 계층으로 구현되었지만, C5는 기존 입력 차원(Input Dimension)에 대해서는 완전 연결 변환(Fully Connected Transformation)과 유사하게 작동하며, 공간 정보(Spatial Information)와 채널 정보(Channel Information)를 압축된 표현으로 통합한다.

F6 계층은 84개의 뉴런으로 구성되며, C5에서 생성된 120차원 표현(120-Dimensional Representation)을 입력으로 전달받는다. 이 계층은 최종 분류(Final Classification)에 적합한 특징을 구성하기 위해 추가적인 비선형 변환(Nonlinear Transformation)을 수행한다. 기존 LeNet-5 아키텍처는 열 개의 유클리드 방사 기저 함수(Euclidean Radial Basis Function, RBF) 출력 유닛을 사용하지만, 현대적인 구현에서는 일반적으로 이를 열 개의 클래스 로짓(Class Logit)을 생성하는 완전 연결 분류 계층(Fully Connected Classification Layer)으로 대체한다.

활성화 함수(Activation Function)는 LeNet의 비선형 표현 능력(Nonlinear Representation Capability)에 필수적인 요소이다. 기존 아키텍처는 스케일링된 쌍곡 탄젠트 활성화 함수(Scaled Hyperbolic Tangent Activation Function)를 사용하여 시각적 특징 사이의 비선형 관계(Nonlinear Relationship)를 모델링할 수 있도록 한다. 현대적인 구현에서는 연산이 더욱 단순하고 활성화 포화(Activation Saturation)와 관련된 문제를 감소시켜 최적화 특성(Optimization Behavior)을 개선할 수 있는 정류 선형 유닛(Rectified Linear Unit, ReLU)을 자주 사용한다.

LeNet의 학습(Training)은 레이블이 지정된 이미지를 신경망에 입력하고, 분류 오차(Classification Error)를 계산하며, 역전파(Backpropagation)를 통해 학습 가능한 매개변수를 갱신하는 과정으로 구성된다. 기울기(Gradient)는 출력 계층(Output Layer)에서 분류 계층, 서브샘플링 계층, 합성곱 계층을 거쳐 역방향으로 전파된다. 합성곱 매개변수(Convolutional Parameter)는 공간적 위치 전반에서 공유되므로 학습 과정에서 각 특징 맵 내부의 여러 위치에서 발생한 기울기 기여분(Gradient Contribution)이 누적된다.

기존 LeNet-5 아키텍처는 약 60,000개의 학습 가능한 매개변수를 포함하며, 이는 이후 등장한 많은 CNN 아키텍처보다 상당히 작은 규모이다. 이러한 간결한 매개변수 구조(Compact Parameter Structure)는 지역 연결성(Local Connectivity), 합성곱 가중치 공유(Convolutional Weight Sharing), 부분적 채널 연결성(Partial Channel Connectivity), 점진적인 공간 축소(Progressive Spatial Reduction)에서 비롯된다. 이러한 특성은 아키텍처의 구조적 제약(Architectural Constraint)이 상대적으로 단순한 인식 작업에 충분한 표현 용량(Representational Capacity)을 유지하면서 연산 복잡도(Computational Complexity)를 감소시킬 수 있음을 보여준다.

PyTorch, TensorFlow, JAX와 같은 현대적인 딥러닝 프레임워크(Deep Learning Framework)에서 LeNet은 두 개의 합성곱 계층, 두 개의 풀링 계층(Pooling Layer), 세 개의 완전 연결 계층(Fully Connected Layer)으로 구성된 단순화된 아키텍처(Simplified Architecture)로 자주 구현된다. 일반적으로 기존의 학습 가능한 서브샘플링 연산은 표준 평균 풀링(Average Pooling) 또는 최대 풀링(Max Pooling)으로 대체된다. 이러한 구현은 기본적인 아키텍처 원리를 유지하면서 현대적인 학습 워크플로(Training Workflow) 및 연산 라이브러리(Computational Library)와의 호환성(Compatibility)을 향상시킨다.

MNIST 데이터셋은 LeNet을 구현하고 평가하기 위한 대표적인 환경을 제공한다. 표준화된 회색조 이미지와 열 개의 숫자 범주(Digit Category)를 통해 개발자는 합성곱 연산, 텐서 차원 변환(Tensor Dimension Transformation), 활성화 함수, 손실 계산(Loss Computation), 매개변수 최적화(Parameter Optimization)를 검토할 수 있다. 현대적인 LeNet 구현은 적절한 전처리(Preprocessing)와 최적화 전략(Optimization Strategy)을 적용하여 학습할 경우 MNIST에서 98% 이상의 분류 정확도(Classification Accuracy)를 달성하는 경우가 많다.

LeNet은 효과적인 아키텍처임에도 불구하고 복잡한 시각 인식 작업(Complex Visual Recognition Task)에 적용할 때 여러 가지 한계를 가진다. 상대적으로 얕은 아키텍처(Shallow Architecture)는 계층적 특징 추출의 깊이를 제한하며, 반복적인 공간 축소는 세밀한 정보(Fine-Grained Information)를 제거할 수 있다. 또한 기존의 입력 해상도와 제한적인 채널 구성(Channel Configuration)은 대규모 자연 이미지 데이터셋(Large-Scale Natural Image Dataset)에 존재하는 다양한 텍스처(Texture), 색상(Color), 객체 스케일(Object Scale), 문맥적 관계(Contextual Relationship)를 표현하기에 충분하지 않다.

LeNet이 확립한 아키텍처 원리(Architectural Principle)는 이후 AlexNet, VGGNet, GoogLeNet, ResNet 및 다양한 CNN 계열(CNN Family)에 영향을 미쳤다. 이러한 후속 아키텍처들은 더욱 깊은 신경망(Deeper Network), 개선된 활성화 함수(Improved Activation Function), 다중 스케일 처리(Multi-Scale Processing), 잔차 연결(Residual Connection), 연산 효율적인 연산(Computationally Efficient Operation)을 도입하였지만, 학습 가능한 합성곱 변환(Trainable Convolutional Transformation)을 통해 계층적 시각 표현(Hierarchical Visual Representation)을 학습한다는 근본적인 개념은 유지하였다.

엔지니어링 관점(Engineering Perspective)에서 LeNet은 교육용 아키텍처(Educational Architecture), 실험 기준 모델(Experimental Baseline), 경량 인식 모델(Lightweight Recognition Model)로서 여전히 중요한 가치를 가진다. 명확하고 이해하기 쉬운 구조는 순전파(Forward Propagation), 기울기 계산(Gradient Computation), 수용 영역 확장(Receptive Field Expansion), 매개변수 공유, 특징 맵 시각화(Feature Map Visualization)를 분석하는 데 적합하다. LeNet에 대한 이해는 더욱 발전된 CNN 아키텍처를 평가하고 자원 인식형 컴퓨터 비전 시스템(Resource-Aware Computer Vision System)을 개발하기 위한 실질적인 기반을 제공한다.

## 05.02 AlexNet [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

AlexNet은 대규모 이미지 인식(Large-Scale Image Recognition)에서 딥러닝(Deep Learning)의 실질적인 효과를 확립한 기념비적인 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처이다. 2012년 Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton에 의해 소개된 AlexNet은 대규모 레이블 데이터셋(Labeled Dataset)을 사용하여 학습된 심층 합성곱 신경망(Deep Convolutional Neural Network)이 수작업 특징(Handcrafted Feature)과 기존 분류기(Conventional Classifier)에 기반한 전통적인 컴퓨터 비전(Computer Vision) 기법보다 상당히 우수한 성능을 달성할 수 있음을 입증하였다.

AlexNet의 개발은 LeNet이 확립한 아키텍처 원리(Architectural Principle)의 중요한 확장을 의미한다. LeNet이 주로 작은 회색조 이미지(Grayscale Image)를 사용한 손글씨 숫자 인식(Handwritten Digit Recognition)을 처리한 반면, AlexNet은 고해상도 컬러 이미지(High-Resolution Color Image)에서 복잡한 객체를 인식하도록 설계되었다. 이러한 전환은 더욱 큰 표현 용량(Representational Capacity), 더욱 깊은 합성곱 처리(Convolutional Processing), 개선된 최적화 기법(Optimization Technique), 상당히 많은 연산 자원(Computational Resource)을 필요로 하였다.

AlexNet은 약 120만 개의 학습 이미지(Training Image)와 1,000개의 객체 범주(Object Category)로 구성된 2012년 ImageNet 대규모 시각 인식 대회(ImageNet Large Scale Visual Recognition Challenge, ILSVRC)에서 획기적인 성능을 달성하였다. AlexNet 연구팀의 대회 제출 모델은 약 15.3%의 상위 5개 오차율(Top-5 Error Rate)을 기록하였으며, 이는 두 번째로 우수한 참가 모델의 26.2%와 비교하여 상당한 성능 향상이었다. 이러한 성과는 컴퓨터 비전 전반에서 딥러닝의 도입을 가속화하였다.

AlexNet 아키텍처는 다섯 개의 합성곱 계층(Convolutional Layer)과 세 개의 완전 연결 계층(Fully Connected Layer)을 포함하여 총 여덟 개의 학습 가능한 계층(Trainable Layer)으로 구성된다. 합성곱 계층은 공간적 특징(Spatial Feature)과 의미적 특징(Semantic Feature)을 점진적으로 추출하며, 완전 연결 계층은 추출된 표현(Representation)을 분류 목적으로 통합한다. 또한 아키텍처는 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수, 최대 풀링(Max Pooling), 지역 응답 정규화(Local Response Normalization, LRN), 드롭아웃 정규화(Dropout Regularization)를 포함한다.

AlexNet은 세 개의 채널로 구성된 RGB 이미지(RGB Image)를 처리하며, 기존 아키텍처에서는 224 × 224 픽셀의 입력 해상도(Input Resolution)를 제시하였다. 널리 사용되는 일부 구현에서는 호환 가능한 특징 맵 차원(Feature Map Dimension)을 유지하기 위해 227 × 227 픽셀 또는 조정된 패딩 구성(Padding Configuration)을 사용한다. 회색조 입력 표현(Grayscale Input Representation)과 비교하여 RGB 이미지는 색상 분포(Color Distribution), 텍스처 변화(Texture Variation), 시각적 채널 사이의 관계에 관한 추가적인 정보를 제공한다.

첫 번째 합성곱 계층은 11 × 11의 공간적 크기와 4의 스트라이드(Stride)를 가진 96개의 필터(Filter)를 적용한다. 이러한 상대적으로 큰 커널(Kernel)은 공간 해상도(Spatial Resolution)를 빠르게 감소시키면서 넓은 범위의 시각적 패턴(Visual Pattern)을 포착한다. 일반적으로 사용되는 입력 및 패딩 구성에서 이 계층은 55 × 55 크기의 96개 특징 맵(Feature Map)을 생성하며, 에지(Edge), 색상 변화(Color Transition), 방향(Orientation), 지역적 텍스처 패턴(Localized Texture Pattern)과 같은 기본적인 구조를 표현한다.

첫 번째 합성곱 계층에 이어 AlexNet은 정류 선형 유닛 활성화 함수(ReLU Activation Function), 지역 응답 정규화(Local Response Normalization), 중첩 최대 풀링(Overlapping Max Pooling)을 적용한다. 풀링 연산(Pooling Operation)은 3 × 3 윈도우(Window)와 2의 스트라이드를 사용하여 공간적 차원(Spatial Dimension)을 55 × 55에서 27 × 27로 감소시킨다. 중첩 풀링(Overlapping Pooling)은 인접한 풀링 영역 사이의 일부 공유 정보를 유지하면서 연산 요구사항(Computational Requirement)을 감소시키고 공간적 변화(Spatial Variation)에 대한 허용성(Tolerance)을 향상시킨다.

두 번째 합성곱 계층은 5 × 5의 공간적 크기를 가진 256개의 필터로 구성된다. 적절한 패딩(Padding)을 통해 공간 해상도를 유지한 후 추가적인 최대 풀링 연산을 적용하여 특징 맵의 크기를 13 × 13으로 감소시킨다. 이 계층은 이전 합성곱 계층에서 추출된 기본 특징(Elementary Feature)을 결합하여 텍스처 조합(Texture Combination), 윤곽선(Contour), 반복 패턴(Repeated Pattern), 지역적 객체 구성 요소(Localized Object Component)와 같은 더욱 복잡한 표현을 구성한다.

세 번째 합성곱 계층은 3 × 3의 공간적 크기를 가진 384개의 필터를 적용한다. 이전 합성곱 단계(Convolutional Stage)와 달리 이 계층에는 공간적 풀링(Spatial Pooling)이 즉시 적용되지 않는다. 연속적인 합성곱 계층에서 특징 맵의 해상도(Feature Map Resolution)를 유지하면 공간 정보(Spatial Information)를 너무 일찍 제거하지 않으면서 추가적인 비선형 변환(Nonlinear Transformation)을 수행하고 점차 복잡해지는 시각적 표현(Visual Representation)을 구성할 수 있다.

네 번째 합성곱 계층 역시 3 × 3의 공간적 크기를 가진 384개의 필터로 구성되며, 다섯 번째 합성곱 계층은 동일한 공간적 크기를 가진 256개의 필터로 구성된다. 이러한 더욱 깊은 합성곱 단계는 저수준 패턴(Low-Level Pattern)을 고수준 시각 구조(High-Level Visual Structure)로 점진적으로 통합한다. 마지막 최대 풀링 연산은 특징 맵의 크기를 13 × 13에서 6 × 6으로 감소시켜 후속 분류 계층(Classification Layer)에 전달할 압축된 표현(Compact Representation)을 생성한다.

생성된 특징 텐서(Feature Tensor)는 6 × 6의 공간적 차원을 가진 256개의 채널로 구성되며, 이는 총 9,216개의 특징값(Feature Value)에 해당한다. 이러한 값은 평탄화(Flattening)를 통해 1차원 표현(One-Dimensional Representation)으로 변환된 후 4,096개의 뉴런(Neuron)으로 구성된 첫 번째 완전 연결 계층에 전달된다. 두 번째 완전 연결 계층 역시 4,096개의 뉴런으로 구성되며, 최종 분류 계층은 ImageNet의 객체 범주에 대응하는 1,000개의 출력 로짓(Output Logit)을 생성한다.

AlexNet에서 가장 영향력 있는 혁신 중 하나는 정류 선형 유닛(ReLU) 활성화 함수의 광범위한 활용이다. ReLU는 음수 입력(Negative Input)에 대해 0을 출력하고 양수 입력값(Positive Input Value)은 그대로 유지한다. 시그모이드(Sigmoid) 및 쌍곡 탄젠트(Hyperbolic Tangent)와 같은 포화 활성화 함수(Saturating Activation Function)와 비교하여 ReLU는 활성화된 뉴런을 통한 더욱 효율적인 기울기 전파(Gradient Propagation)를 지원할 수 있으며, 심층 신경망(Deep Neural Network)의 최적화를 상당히 가속화할 수 있다.

AlexNet은 인접한 특징 채널(Feature Channel) 사이의 경쟁(Competition)을 촉진하는 메커니즘으로 지역 응답 정규화(Local Response Normalization, LRN)도 도입하였다. 이러한 연산은 동일한 공간적 위치(Spatial Location)에 존재하는 인접 채널의 응답에 따라 개별 활성화값(Activation Value)을 정규화한다. LRN은 기존 아키텍처의 설계에 기여하였지만, 이후의 CNN 계열에서는 대부분 더욱 효과적인 정규화 기법(Normalization Method)으로 대체되거나 완전히 생략되었다.

또 다른 중요한 아키텍처 구성 요소(Architectural Component)는 학습 과정에서 처음 두 개의 완전 연결 계층에 적용되는 드롭아웃(Dropout)이다. 드롭아웃은 지정된 확률에 따라 뉴런의 활성화값을 무작위로 비활성화하며, AlexNet에서는 일반적으로 50%의 확률을 사용한다. 이러한 정규화 기법(Regularization Technique)은 뉴런 사이의 과도한 의존성(Excessive Dependence)을 감소시키고 학습 샘플(Training Example)의 암기(Memorization)를 억제하며, 이전에 관찰하지 않은 이미지에 대한 일반화(Generalization) 성능을 향상시킨다.

데이터 증강(Data Augmentation)은 AlexNet의 성공적인 학습에서 중요한 역할을 수행하였다. 기존 학습 절차(Training Procedure)는 무작위 이미지 자르기(Random Image Cropping), 수평 반전(Horizontal Reflection), 주성분 분석(Principal Component Analysis, PCA)에 기반한 색상 강도 변환(Color Intensity Transformation)을 활용하였다. 이러한 연산은 추가적인 수작업 레이블 이미지(Manually Labeled Image)를 필요로 하지 않으면서 학습 샘플의 다양성(Diversity)을 증가시켰으며, 신경망이 시각적 변화에 대해 더욱 강건한 표현(Robust Representation)을 학습하도록 지원하였다.

기존 AlexNet 구현은 각각 3GB의 메모리를 탑재한 두 개의 NVIDIA GTX 580 GPU를 사용하여 학습되었다. 단일 GPU에서 전체 학습 작업 부하(Training Workload)를 수용하기 어려웠기 때문에 신경망은 두 개의 장치에 걸쳐 분할(Network Partitioning)되었다. 일부 합성곱 계층은 그룹 합성곱(Grouped Convolution)에 해당하는 제한된 채널 연결성(Restricted Channel Connectivity)을 사용하였으며, 선택된 계층은 두 연산 분할 영역(Computational Partition) 사이에서 정보를 교환하였다.

AlexNet은 약 6,000만 개의 학습 가능한 매개변수(Trainable Parameter)를 포함하며, 대부분의 매개변수는 완전 연결 계층에 집중되어 있다. 이러한 상당한 매개변수 수(Parameter Count)는 높은 분류 용량(Classification Capacity)을 제공하였지만, 메모리 소비량(Memory Consumption)과 연산 요구사항도 증가시켰다. 따라서 이 아키텍처는 대부분의 산술 연산 작업 부하(Arithmetic Workload)를 차지하는 합성곱 연산과 매개변수 저장 공간(Parameter Storage)의 대부분을 차지하는 완전 연결 처리(Fully Connected Processing) 사이의 차이를 보여준다.

기존 학습 절차는 모멘텀(Momentum), 가중치 감쇠(Weight Decay), 점진적으로 조정되는 학습률(Learning Rate)을 포함한 확률적 경사 하강법(Stochastic Gradient Descent, SGD)을 사용하였다. 이러한 최적화 메커니즘(Optimization Mechanism)은 ReLU 활성화 함수, 드롭아웃, 데이터 증강과 함께 작동하여 학습을 안정화하고 과적합(Overfitting)을 감소시켰다. AlexNet은 성공적인 딥러닝이 신경망 아키텍처뿐만 아니라 학습 절차의 체계적이고 조화로운 설계(Coordinated Design)에도 의존한다는 사실을 입증하였다.

현대적인 AlexNet 구현은 PyTorch 및 TensorFlow와 같은 딥러닝 프레임워크(Deep Learning Framework)에서 제공된다. 이러한 구현은 일반적으로 기존의 다중 GPU 연결 구조(Multi-GPU Connectivity)를 단순화하고 지역 응답 정규화를 생략하며, 호환 가능한 분류기 입력 차원(Classifier Input Dimension)을 유지하기 위해 적응형 평균 풀링(Adaptive Average Pooling)을 사용한다. 따라서 현대적인 AlexNet 변형 모델(AlexNet Variant)은 기본적인 합성곱 설계(Convolutional Design)를 유지하면서도 2012년의 기존 아키텍처와 구조적으로 다를 수 있다.

AlexNet은 역사적 중요성(Historical Importance)에도 불구하고 이후 등장한 CNN 아키텍처와 비교할 때 여러 가지 한계를 가진다. 초기 계층의 큰 합성곱 커널과 급격한 공간 축소(Aggressive Spatial Reduction)는 세밀한 시각 정보(Fine-Grained Visual Information)를 제거할 수 있다. 또한 대규모 완전 연결 계층은 상당한 매개변수 오버헤드(Parameter Overhead)를 발생시킨다. 이후의 아키텍처들은 더욱 작은 합성곱 커널, 전역 평균 풀링(Global Average Pooling), 잔차 연결(Residual Connection), 더욱 효율적인 특징 변환 메커니즘(Feature Transformation Mechanism)을 통해 이러한 한계를 해결하였다.

AlexNet은 VGGNet, GoogLeNet, ResNet 및 기타 고급 합성곱 아키텍처(Advanced Convolutional Architecture)의 발전을 위한 중요한 기반을 확립하였다. 네트워크 깊이(Network Depth)의 증가, 학습 데이터셋(Training Dataset)의 확장, GPU 가속(GPU Acceleration)의 활용이 시각 인식 성능을 상당히 향상시킬 수 있음을 입증하였다. 또한 이러한 성공은 전이 학습(Transfer Learning)을 통해 특화된 컴퓨터 비전 응용 분야에 적용할 수 있는 사전 학습된 CNN 백본(Pretrained CNN Backbone)의 발전을 촉진하였다.

엔지니어링 관점(Engineering Perspective)에서 AlexNet은 대규모 합성곱 학습(Large-Scale Convolutional Learning)을 이해하기 위한 역사적 벤치마크(Historical Benchmark)이자 교육용 모델(Educational Model)로서 여전히 중요한 가치를 가진다. 이 아키텍처는 특징 맵 차원, 수용 영역(Receptive Field), 활성화 함수, 매개변수 분포(Parameter Distribution), 정규화(Regularization), 하드웨어 가속(Hardware Acceleration) 사이의 관계를 보여준다. AlexNet에 대한 이해는 이후의 아키텍처 혁신(Architectural Innovation)을 평가하고 실질적인 시각 인식 작업(Practical Visual Recognition Task)을 위한 효과적인 딥러닝 시스템(Deep Learning System)을 설계하는 데 필수적인 기반을 제공한다.

## 05.03 VGGNet [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

VGGNet은 대규모 시각 인식(Large-Scale Visual Recognition)에서 네트워크 깊이(Network Depth)와 일관된 아키텍처 설계(Consistent Architectural Design)의 중요성을 입증한 고전적인 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처이다. 옥스퍼드대학교의 시각 기하학 그룹(Visual Geometry Group, VGG)에 소속된 Karen Simonyan과 Andrew Zisserman에 의해 개발되었으며, 2014년 연구 논문인 「대규모 이미지 인식을 위한 매우 깊은 합성곱 신경망(Very Deep Convolutional Networks for Large-Scale Image Recognition)」을 통해 소개되었다.

VGGNet의 개발은 AlexNet이 확립한 아키텍처 원리(Architectural Principle)의 체계적인 확장을 의미한다. AlexNet이 상대적으로 큰 합성곱 커널(Convolutional Kernel)과 이질적인 계층 구성(Heterogeneous Layer Configuration)을 사용한 반면, VGGNet은 주로 작은 합성곱 커널에 기반한 균일한 설계(Uniform Design)를 채택하였다. 핵심 목표는 네트워크 깊이의 증가가 시각적 표현 품질(Visual Representation Quality)과 이미지 분류 성능(Image Classification Performance)에 어떠한 영향을 미치는지 조사하는 것이었다.

VGGNet은 2014년 ImageNet 대규모 시각 인식 대회(ImageNet Large Scale Visual Recognition Challenge, ILSVRC)에서 이미지 분류(Image Classification) 부문 2위와 객체 위치 추정(Object Localization) 부문 1위를 기록하며 뛰어난 성능을 달성하였다. 이러한 결과는 정교하게 구성된 심층 합성곱 신경망(Deep Convolutional Neural Network)이 높은 판별력을 가진 시각적 표현(Discriminative Visual Representation)을 학습할 수 있음을 입증하였다. 이후 이 아키텍처는 컴퓨터 비전(Computer Vision) 연구와 실질적인 딥러닝(Deep Learning) 응용 분야에서 널리 활용되는 기준 모델(Baseline)이 되었다.

VGGNet의 기본적인 설계 원리(Design Principle)는 큰 커널을 가진 개별 계층에 의존하는 대신, 3 × 3 커널을 사용하는 여러 합성곱 계층(Convolutional Layer)을 연속적으로 쌓는 것이다. 각 합성곱 연산(Convolution Operation)은 일반적으로 1의 스트라이드(Stride)와 1픽셀의 패딩(Padding)을 사용하여 공간적 차원(Spatial Dimension)을 유지한다. 이러한 일관된 구성(Consistent Configuration)은 아키텍처의 구축을 단순화하는 동시에 신경망이 점차 복잡해지는 비선형 특징 변환(Nonlinear Feature Transformation)을 수행할 수 있도록 한다.

스트라이드가 1인 두 개의 연속적인 3 × 3 합성곱 계층은 하나의 5 × 5 합성곱 계층과 동일한 이론적 수용 영역(Theoretical Receptive Field)을 제공한다. 마찬가지로 세 개의 연속적인 3 × 3 합성곱 계층은 7 × 7의 이론적 수용 영역을 제공한다. 이러한 구성은 VGGNet이 더욱 넓은 공간적 관계(Spatial Relationship)를 포착하는 동시에 합성곱 연산 사이에 추가적인 활성화 함수(Activation Function)를 도입하여 비선형 표현 용량(Nonlinear Representation Capacity)을 증가시킬 수 있도록 한다.

작은 합성곱 커널을 여러 층으로 쌓는 방식은 학습 가능한 매개변수(Trainable Parameter)의 수도 감소시킬 수 있다. 입력 채널(Input Channel)과 출력 채널(Output Channel)의 수가 동일하다고 가정하면, 하나의 7 × 7 합성곱은 채널 수의 제곱에 49를 곱한 만큼의 가중치(Weight)를 필요로 하지만, 세 개의 연속적인 3 × 3 합성곱은 채널 수의 제곱에 27을 곱한 만큼의 가중치만 필요로 한다. 이러한 구성은 추가적인 비선형 처리 단계(Nonlinear Processing Stage)를 제공하면서 합성곱 매개변수(Convolutional Parameter)의 수를 약 45% 감소시킨다.

VGG 아키텍처 계열(VGG Architecture Family)은 서로 다른 네트워크 깊이를 가진 여러 구성을 포함하며, 그중 VGG16과 VGG19가 가장 널리 알려져 있다. VGG16은 열세 개의 합성곱 계층과 세 개의 완전 연결 계층(Fully Connected Layer)으로 구성되며, VGG19는 열여섯 개의 합성곱 계층과 세 개의 완전 연결 계층으로 구성된다. 모델 이름의 숫자 접미사(Numerical Suffix)는 기존 아키텍처에서 학습 가능한 가중치(Trainable Weight)를 포함하는 전체 계층의 수를 나타낸다.

VGGNet은 일반적으로 224 × 224 픽셀의 공간적 차원을 가진 RGB 이미지(RGB Image)를 입력으로 전달받는다. 합성곱 아키텍처(Convolutional Architecture)는 여러 개의 합성곱 계층과 그 뒤에 위치한 최대 풀링(Max Pooling)으로 구성되는 다섯 개의 순차적 블록(Sequential Block)으로 조직된다. 정보가 이러한 블록을 통과함에 따라 공간 해상도(Spatial Resolution)는 점진적으로 감소하고 특징 채널(Feature Channel)의 수는 증가하며, 이를 통해 점차 추상적인 시각적 표현(Abstract Visual Representation)을 계층적으로 추출할 수 있다.

VGG16의 첫 번째 합성곱 블록(Convolutional Block)은 각각 3 × 3 커널을 사용하여 64개의 출력 채널을 생성하는 두 개의 합성곱 계층으로 구성된다. 공간적 패딩(Spatial Padding)은 두 합성곱 연산 전체에서 기존의 224 × 224 해상도를 유지한다. 이후 2의 스트라이드를 가진 2 × 2 최대 풀링 연산(Max Pooling Operation)은 특징 맵 해상도(Feature Map Resolution)를 112 × 112로 감소시키며, 주요 지역 응답(Prominent Local Response)을 유지하는 동시에 연산 요구사항(Computational Requirement)을 감소시킨다.

두 번째 합성곱 블록은 128개의 출력 채널을 가진 두 개의 합성곱 계층으로 구성된다. 이러한 계층은 첫 번째 블록에서 추출된 기본 특징(Elementary Feature)을 결합하여 윤곽선(Contour), 텍스처 패턴(Texture Pattern), 지역적 구조 관계(Local Structural Relationship)를 포함하는 더욱 복잡한 표현(Complex Representation)을 구성한다. 추가적인 최대 풀링 연산은 확장된 채널 표현(Channel Representation)을 유지하면서 공간 해상도를 112 × 112에서 56 × 56으로 감소시킨다.

세 번째 합성곱 블록은 각각 256개의 출력 채널을 생성하는 세 개의 합성곱 계층으로 구성된다. 연속적인 합성곱 연산의 수가 증가함에 따라 공간 축소(Spatial Reduction)가 수행되기 전에 추가적인 비선형 변환(Nonlinear Transformation)을 수행할 수 있다. 마지막 합성곱 연산 이후 최대 풀링은 특징 맵의 해상도를 56 × 56에서 28 × 28로 감소시키며, 신경망이 점차 복잡해지는 시각적 구조(Visual Structure)를 포착할 수 있도록 한다.

네 번째 합성곱 블록은 512개의 출력 채널을 가진 세 개의 합성곱 계층으로 구성된다. 이 단계에서 신경망은 상당히 확장된 수용 영역(Receptive Field)을 가지며, 원본 이미지(Original Image)의 더욱 넓은 영역에서 정보를 통합할 수 있다. 생성된 표현은 객체 구성 요소(Object Component), 특징적인 텍스처 배열(Distinctive Texture Arrangement), 고수준 공간 구성(High-Level Spatial Configuration)에 반응할 수 있다. 이후 최대 풀링은 공간 해상도를 14 × 14로 감소시킨다.

다섯 번째 합성곱 블록 역시 512개의 출력 채널을 가진 세 개의 합성곱 계층으로 구성된다. 이러한 계층은 마지막 최대 풀링 연산이 공간적 차원을 14 × 14에서 7 × 7로 감소시키기 전에 고수준 시각적 표현(High-Level Visual Representation)을 더욱 정교하게 개선한다. 생성된 특징 텐서(Feature Tensor)는 512개의 채널과 25,088개의 특징값(Feature Value)을 포함하며, 이전 특징 맵과 비교하여 상대적으로 압축된 공간적 표현(Compact Spatial Representation)을 형성한다.

최종 특징 텐서(Final Feature Tensor)는 평탄화(Flattening) 과정을 거쳐 세 개의 완전 연결 계층으로 전달된다. 처음 두 개의 완전 연결 계층은 각각 4,096개의 뉴런(Neuron)으로 구성되며, 마지막 계층은 ImageNet의 객체 범주(Object Category)에 대응하는 1,000개의 출력 로짓(Output Logit)을 생성한다. 분류 과정에서 이러한 로짓은 소프트맥스 함수(Softmax Function)를 통해 정규화된 클래스 확률(Normalized Class Probability)로 변환될 수 있으며, 이를 통해 신경망은 각 범주에 해당하는 상대적 가능성(Relative Likelihood)을 추정할 수 있다.

VGG19는 세 번째, 네 번째, 다섯 번째 합성곱 블록에 각각 하나의 합성곱 계층을 추가하여 VGG16의 구성을 확장한다. 이러한 추가 계층(Additional Layer)은 기본적인 공간 축소 일정(Spatial Reduction Schedule)이나 채널 구성(Channel Configuration)을 변경하지 않으면서 네트워크 깊이를 증가시킨다. VGG19는 더욱 큰 표현 용량(Representational Capacity)을 제공하지만, 증가된 연산 요구사항이 모든 데이터셋(Dataset)이나 응용 분야에서 반드시 우수한 성능을 보장하는 것은 아니다.

VGGNet은 은닉 합성곱 계층(Hidden Convolutional Layer)과 은닉 완전 연결 계층(Hidden Fully Connected Layer) 이후에 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수를 적용한다. 이러한 활성화 함수는 신경망이 시각적 특징(Visual Feature) 사이의 복잡한 관계를 학습할 수 있도록 비선형 변환을 도입한다. AlexNet과 달리 주요 VGG 구성은 지역 응답 정규화(Local Response Normalization, LRN)에 의존하지 않으며, 이는 해당 연산이 추가적인 비용을 정당화할 만큼 충분한 성능 향상을 제공하지 않았다는 실험적 관찰(Experimental Observation)을 반영한다.

기존 VGGNet의 학습 절차(Training Procedure)는 모멘텀(Momentum), 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 학습률 조정(Learning Rate Adjustment)을 포함한 확률적 경사 하강법(Stochastic Gradient Descent, SGD)을 사용하였다. 데이터 증강(Data Augmentation)에는 무작위 이미지 자르기(Random Image Cropping), 수평 반전(Horizontal Reflection), 색상 변환(Color Transformation)이 포함되었다. 일부 구성에서는 학습 이미지(Training Image)를 서로 다른 공간적 스케일(Spatial Scale)로 처리하여 자연 이미지(Natural Image) 내에서 다양한 크기와 위치로 나타나는 객체를 인식하는 능력을 향상시켰다.

VGGNet은 아키텍처의 단순성(Architectural Simplicity)에도 불구하고 상당히 많은 학습 가능한 매개변수를 포함한다. 기존 ImageNet 분류 구성(ImageNet Classification Configuration)에서 VGG16은 약 1억 3,800만 개의 매개변수를 포함하며, VGG19는 약 1억 4,400만 개의 매개변수를 포함한다. 대부분의 매개변수는 완전 연결 계층에 집중되어 있으며, 특히 평탄화된 합성곱 표현(Flattened Convolutional Representation)을 4,096개의 뉴런으로 구성된 첫 번째 분류 계층(Classification Layer)에 연결하는 변환에 집중되어 있다.

VGGNet의 연산 요구사항(Computational Requirement) 역시 상당히 높은데, 이는 상대적으로 큰 공간적 차원과 많은 채널 수(Channel Count)를 가진 특징 맵에 표준 합성곱(Standard Convolution)이 반복적으로 적용되기 때문이다. 개별 3 × 3 커널은 간결하지만, 깊은 합성곱 블록 전반에 걸친 광범위한 적용은 상당한 산술 연산 작업 부하(Arithmetic Workload)를 발생시킨다. 따라서 VGGNet은 학습(Training)과 추론(Inference) 과정에서 상당한 연산 처리 능력(Processing Power), 활성화 메모리(Activation Memory), 메모리 대역폭(Memory Bandwidth)을 필요로 한다.

VGGNet은 사전 학습된 합성곱 계층(Pretrained Convolutional Layer)이 재사용 가능한 시각적 표현(Reusable Visual Representation)을 제공하기 때문에 전이 학습(Transfer Learning) 분야에서 특히 큰 영향을 미쳤다. 개발자는 기존 분류 계층을 제거하고 작업별 예측 헤드(Task-Specific Prediction Head)를 연결한 후 특화된 데이터셋(Specialized Dataset)을 사용하여 선택된 합성곱 블록을 미세 조정(Fine-Tuning)할 수 있다. 이러한 접근 방식은 이미지 분류, 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 의료 영상(Medical Imaging), 산업용 시각 검사(Industrial Visual Inspection)에 적용되어 왔다.

VGGNet의 규칙적인 블록 구조(Regular Block Structure)는 특징 시각화(Feature Visualization)와 해석 가능성 연구(Interpretability Research)에서도 유용하다. 서로 다른 네트워크 깊이에서 중간 특징 맵(Intermediate Feature Map)을 분석함으로써 기본적인 공간적 패턴(Elementary Spatial Pattern)이 더욱 추상적인 표현으로 발전하는 과정을 조사할 수 있다. 또한 사전 학습된 VGG 신경망에서 추출된 특징은 지각적 손실 함수(Perceptual Loss Function), 신경망 스타일 전이(Neural Style Transfer), 이미지 재구성(Image Reconstruction) 응용 분야에서도 활용되어 왔다.

일부 현대적인 VGGNet 구현은 최적화 안정성(Optimization Stability)을 향상시키기 위해 합성곱 계층 이후에 배치 정규화(Batch Normalization)를 적용한다. 일반적으로 VGG16-BN과 VGG19-BN으로 지정되는 이러한 변형 모델(Variant Model)은 2014년에 소개된 기존 아키텍처와 차이가 있다. 또한 딥러닝 프레임워크(Deep Learning Framework)는 분류 계층 이전에 적응형 평균 풀링(Adaptive Average Pooling)을 제공하는 경우가 많으며, 이를 통해 지원되는 서로 다른 이미지 해상도(Image Resolution)에서도 호환 가능한 분류기 입력 차원(Classifier Input Dimension)을 유지할 수 있다.

VGGNet의 한계는 더욱 효율적인 특징 변환(Feature Transformation), 대안적인 연결 패턴(Alternative Connectivity Pattern), 감소된 분류 오버헤드(Classification Overhead)와 관련된 후속 아키텍처 혁신(Architectural Innovation)을 촉진하였다. GoogLeNet은 병렬 인셉션 모듈(Parallel Inception Module)과 차원 축소(Dimensionality Reduction)를 도입하였으며, ResNet은 잔차 연결(Residual Connection)을 통해 최적화 문제(Optimization Difficulty)를 해결하였다. 이후의 아키텍처들은 연산 효율성(Computational Efficiency)과 메모리 효율성(Memory Efficiency)을 향상시키기 위해 전역 평균 풀링(Global Average Pooling)과 경량 합성곱 연산(Lightweight Convolutional Operation)을 점차 적극적으로 채택하였다.

엔지니어링 관점(Engineering Perspective)에서 VGGNet은 네트워크 깊이, 수용 영역 확장(Receptive Field Expansion), 특징 계층 구조(Feature Hierarchy), 매개변수 분포(Parameter Distribution), 연산 복잡도(Computational Complexity)를 연구하기 위한 명확한 아키텍처 기준 모델(Architectural Baseline)로서 여전히 중요한 가치를 가진다. 일관된 합성곱 블록은 CNN을 처음부터 구현(Implementation from Scratch)하고 아키텍처 수정(Architectural Modification)에 따른 차이를 비교하기 위한 접근하기 쉬운 환경을 제공한다. VGGNet에 대한 이해는 이후의 CNN 계열(CNN Family)과 현대적인 컴퓨터 비전 백본(Modern Computer Vision Backbone)을 연구하기 위한 중요한 기반을 확립한다.

## 05.04 GoogLeNet Inception [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

GoogLeNet은 인셉션 모듈(Inception Module)을 통해 심층 시각 표현 학습(Deep Visual Representation Learning)에 대한 연산 효율적인 접근 방식을 도입한 고전적인 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처이다. Google의 Christian Szegedy와 그의 동료들에 의해 개발된 GoogLeNet은 2014년 연구 논문인 「합성곱을 통한 심층화(Going Deeper with Convolutions)」를 통해 소개되었다. 이 아키텍처는 네트워크 깊이(Network Depth)와 너비(Network Width)의 증가가 반드시 학습 가능한 매개변수(Trainable Parameter)의 비례적인 증가를 요구하지는 않는다는 사실을 입증하였다.

GoogLeNet은 2014년 ImageNet 대규모 시각 인식 대회(ImageNet Large Scale Visual Recognition Challenge, ILSVRC)의 이미지 분류(Image Classification) 부문에서 1위를 차지하였다. 대회에 제출된 모델은 약 6.67%의 상위 5개 분류 오차율(Top-5 Classification Error Rate)을 달성하여 이전 CNN 아키텍처보다 상당한 성능 향상을 보여주었다. 이러한 성과는 심층 신경망(Deep Neural Network)에서 연산 효율성(Computational Efficiency), 다중 스케일 특징 추출(Multi-Scale Feature Extraction), 정교하게 설계된 연결 패턴(Connectivity Pattern)의 중요성을 강조하였다.

GoogLeNet의 개발은 기존 순차적 합성곱 아키텍처(Sequential Convolutional Architecture)와 관련된 여러 가지 한계를 해결하기 위한 것이었다. AlexNet과 VGGNet과 같은 신경망의 깊이와 채널 너비(Channel Width)를 증가시키면 일반적으로 연산 복잡도(Computational Complexity), 메모리 소비량(Memory Consumption), 매개변수 요구량(Parameter Requirement)이 증가한다. GoogLeNet은 개별 연산의 연산 비용(Computational Cost)을 제어하면서 병렬 특징 추출(Parallel Feature Extraction)을 통해 표현 용량(Representational Capacity)을 확장하는 대안적인 아키텍처 전략(Architectural Strategy)을 도입하였다.

GoogLeNet의 핵심 구성 요소는 동일한 입력 특징 텐서(Input Feature Tensor)를 여러 개의 병렬 연산 분기(Parallel Computational Branch)를 통해 처리하는 인셉션 모듈(Inception Module)이다. 이러한 분기들은 서로 다른 공간적 크기를 가진 합성곱 커널(Convolutional Kernel)과 풀링 연산(Pooling Operation)을 사용한다. 생성된 특징 맵(Feature Map)은 채널 차원(Channel Dimension)을 따라 연결(Concatenation)되며, 이를 통해 신경망은 여러 공간적 스케일(Spatial Scale)에서 추출된 시각 정보를 포함하는 통합 표현(Unified Representation)을 구성할 수 있다.

기본적인 인셉션 모듈은 1 × 1 합성곱(Convolution), 3 × 3 합성곱, 5 × 5 합성곱, 최대 풀링(Max Pooling)을 포함하는 병렬 분기(Parallel Branch)로 구성된다. 각 분기는 입력 표현(Input Representation)의 서로 다른 특성을 포착한다. 작은 합성곱 커널은 지역적 관계(Localized Relationship)를 강조하고, 큰 커널은 더욱 넓은 공간적 구조(Spatial Structure)를 포착하며, 풀링 연산은 주요 응답(Prominent Response)을 유지하면서 지역적 공간 변화(Local Spatial Variation)에 대한 일정 수준의 허용성(Tolerance)을 제공한다.

고차원 특징 텐서(High-Dimensional Feature Tensor)에 여러 합성곱 연산을 직접 적용하면 상당한 연산 오버헤드(Computational Overhead)가 발생할 수 있다. GoogLeNet은 연산 비용이 높은 3 × 3 및 5 × 5 합성곱 이전에 1 × 1 합성곱 계층(Convolutional Layer)을 배치하여 이러한 문제를 해결한다. 이러한 사전 변환(Preliminary Transformation)은 입력 채널(Input Channel)의 수를 감소시켜 후속 합성곱 계층에서 필요한 산술 연산(Arithmetic Operation)과 학습 가능한 매개변수의 수를 줄인다.

1 × 1 합성곱은 각각의 공간적 위치(Spatial Location)에서 채널 차원에 걸쳐 학습 가능한 변환(Learnable Transformation)을 수행한다. 인접한 공간적 위치에서 정보를 직접 통합하지는 않지만, 채널 표현(Channel Representation)을 결합하거나 압축하거나 확장할 수 있다. 이후 비선형 활성화 함수(Nonlinear Activation Function)를 적용하면 표현 유연성(Representational Flexibility)도 증가하므로, 심층 합성곱 신경망에서 차원 축소(Dimensionality Reduction)와 특징 정제(Feature Refinement)를 수행하는 데 유용하다.

차원 축소의 연산적 이점(Computational Advantage)은 많은 채널을 포함하는 특징 맵을 처리할 때 특히 중요해진다. 예를 들어, 256개의 채널을 포함하는 입력에 128개의 출력 채널(Output Channel)을 가진 5 × 5 합성곱을 직접 적용하면 819,200개의 가중치(Weight)가 필요하다. 1 × 1 합성곱을 통해 입력 채널을 32개로 감소시키면 전체 가중치 수는 110,592개로 줄어들며, 이는 편향 매개변수(Bias Parameter)를 제외할 경우 약 86.5%의 감소에 해당한다.

인셉션 모듈의 풀링 분기(Pooling Branch)는 일반적으로 1의 스트라이드(Stride)와 적절한 패딩(Padding)을 사용하는 3 × 3 최대 풀링 연산을 적용한다. 이후 1 × 1 합성곱은 풀링된 표현(Pooled Representation)을 제어된 수의 출력 채널로 투영(Projection)한다. 이러한 풀링 투영(Pooling Projection)은 합성곱 분기(Convolutional Branch)에서 포착되지 않을 수 있는 상호 보완적 정보(Complementary Information)를 유지하면서 과도한 채널 확장(Channel Expansion)을 방지한다.

인셉션 모듈 내부의 모든 병렬 분기는 서로 호환되는 공간적 차원(Spatial Dimension)을 가진 특징 맵을 생성하도록 구성된다. 각 분기의 출력을 채널 차원을 따라 연결할 수 있도록 패딩과 스트라이드 설정이 선택된다. 원소별 덧셈(Element-Wise Addition)과 달리 채널 연결(Channel Concatenation)은 각 분기에서 생성된 개별 특징 표현(Feature Representation)을 유지하며, 후속 계층이 서로 다른 공간적 스케일에서 추출된 특징 사이의 관계를 학습할 수 있도록 한다.

인셉션 v1(Inception v1)으로도 알려진 기존 GoogLeNet 아키텍처는 가장 깊은 주 연산 경로(Main Computational Path)를 기준으로 학습 가능한 매개변수를 포함하는 22개의 계층으로 구성된다. 또한 연속적인 처리 단계(Processing Stage)에 걸쳐 배치된 아홉 개의 인셉션 모듈을 포함한다. 상당한 네트워크 깊이에도 불구하고 차원 축소, 제어된 채널 할당(Controlled Channel Allocation), 대규모 은닉 완전 연결 계층(Hidden Fully Connected Layer)의 제거를 통해 상대적으로 간결한 매개변수 구조(Compact Parameter Structure)를 유지한다.

GoogLeNet은 일반적으로 224 × 224 픽셀의 공간적 차원을 가진 RGB 이미지(RGB Image)를 입력으로 전달받는다. 초기 처리 단계(Initial Processing Stage)는 64개의 출력 채널과 2의 스트라이드를 가진 7 × 7 합성곱을 적용한 후 최대 풀링과 추가적인 합성곱 변환(Convolutional Transformation)을 수행한다. 이러한 연산은 기본적인 시각적 특징(Foundational Visual Feature)을 추출하면서 공간 해상도(Spatial Resolution)를 빠르게 감소시키고, 후속 다중 분기 인셉션 처리(Multi-Branch Inception Processing)를 위한 입력 표현을 준비한다.

초기 인셉션 단계(Early Inception Stage)는 28 × 28의 공간적 차원을 가진 특징 맵에서 작동하는 Inception 3a와 Inception 3b 모듈을 포함한다. 이러한 모듈은 공간 해상도를 유지하면서 채널 표현을 점진적으로 확장한다. Inception 3a는 256개의 출력 채널을 생성하며, Inception 3b는 480개의 출력 채널을 생성한다. 이후 최대 풀링 연산은 공간적 차원을 14 × 14로 감소시킨다.

중간 처리 단계(Intermediate Processing Stage)는 Inception 4a부터 Inception 4e까지 지정된 다섯 개의 연속적인 인셉션 모듈로 구성된다. 이러한 모듈은 14 × 14의 공간 해상도에서 작동하면서 특징 표현을 점진적으로 변환한다. 병렬 합성곱 분기(Parallel Convolutional Branch)는 객체 구성 요소(Object Component), 텍스처 배열(Texture Arrangement), 공간적 관계(Spatial Relationship)를 포함하여 고수준 시각 인식(High-Level Visual Recognition)에 기여하는 점차 복잡해지는 패턴을 포착한다.

최종 인셉션 단계(Final Inception Stage)는 7 × 7의 공간적 차원을 가진 특징 맵에서 작동하는 Inception 5a와 Inception 5b 모듈을 포함한다. 이러한 모듈은 각각 832개와 1,024개의 출력 채널을 생성한다. 이러한 네트워크 깊이에서 신경망은 원본 이미지(Original Image)의 넓은 영역으로부터 정보를 통합하여 복잡한 객체 범주(Object Category)를 구분하는 데 적합한 고수준 의미적 표현(High-Level Semantic Representation)을 구성한다.

GoogLeNet과 이전 CNN 사이의 가장 중요한 아키텍처 차이(Architectural Difference) 중 하나는 최종 분류 계층(Final Classification Layer) 이전에 전역 평균 풀링(Global Average Pooling, GAP)을 사용한다는 것이다. 전체 공간적 특징 텐서(Spatial Feature Tensor)를 평탄화(Flattening)하여 여러 개의 대규모 완전 연결 계층(Fully Connected Layer)에 전달하는 대신, 전역 평균 풀링은 각 특징 채널(Feature Channel)의 공간적 평균(Spatial Average)을 계산한다. 이러한 연산은 1,024개의 특징값(Feature Value)을 포함하는 압축된 표현(Compact Representation)을 생성한다.

전역 평균 풀링의 출력에는 드롭아웃(Dropout)과 ImageNet 객체 범주에 대응하는 1,000개의 출력 로짓(Output Logit)을 생성하는 최종 선형 분류 계층(Final Linear Classification Layer)이 적용된다. 이러한 분류 설계(Classification Design)는 AlexNet과 VGGNet에서 사용되는 대규모 완전 연결 분류기(Fully Connected Classifier)와 비교하여 매개변수 요구량을 상당히 감소시킨다. 또한 합성곱 백본(Convolutional Backbone)이 최종 분류에 필요한 의미 있는 정보를 포함하는 특징 채널을 생성하도록 유도한다.

GoogLeNet은 추가적으로 중간 인셉션 모듈(Intermediate Inception Module), 구체적으로 Inception 4a와 Inception 4d에 연결된 두 개의 보조 분류기(Auxiliary Classifier)를 포함한다. 이러한 보조 분기(Auxiliary Branch)는 학습 과정에서 추가적인 분류 예측(Classification Prediction)을 생성한다. 주요 목적은 중간 네트워크 단계(Intermediate Network Stage)를 통한 기울기 전파(Gradient Propagation)를 개선하고 추가적인 지도 신호(Supervision)를 제공하여 상대적으로 깊은 신경망의 학습과 관련된 최적화 문제(Optimization Difficulty)를 해결하는 것이다.

학습 과정에서 보조 분류 손실(Auxiliary Classification Loss)은 가중치가 적용된 기여분(Weighted Contribution)을 통해 주 분류 손실(Primary Classification Loss)과 결합된다. 기존 아키텍처에서는 각각의 보조 손실(Auxiliary Loss)에 주 손실(Main Loss) 대비 0.3의 가중치가 적용된다. 이러한 추가적인 학습 목적(Additional Objective)은 매개변수 최적화(Parameter Optimization)를 지원하면서 중간 특징 표현(Intermediate Feature Representation)이 높은 판별력(Discriminative Capability)을 가지도록 유도한다. 보조 분류기는 추론(Inference) 과정에서 제거되므로 배포된 모델(Deployed Model)의 연산 작업 부하(Computational Workload)에 영향을 미치지 않는다.

GoogLeNet의 주 추론 신경망(Main Inference Network)은 구현 세부 사항(Implementation Detail)과 매개변수 계산 기준(Counting Convention)에 따라 약 600만\\\~700만 개의 학습 가능한 매개변수를 포함한다. 이러한 매개변수 수(Parameter Count)는 AlexNet의 약 6,000만 개 및 VGG16의 약 1억 3,800만 개보다 상당히 적다. 그러나 병렬 분기, 텐서 연결(Tensor Concatenation), 메모리 접근 패턴(Memory Access Pattern) 역시 실행 성능(Execution Performance)에 영향을 미치므로 매개변수 효율성(Parameter Efficiency)이 추론 지연 시간(Inference Latency)을 직접적으로 결정하지는 않는다.

기존 인셉션 아키텍처는 이후 여러 세대의 인셉션 신경망(Inception Network)이 발전하기 위한 기반을 확립하였다. 후속 변형 모델(Variant Model)은 배치 정규화(Batch Normalization), 분해 합성곱(Factorized Convolution), 개선된 차원 축소(Improved Dimensionality Reduction), 더욱 정교한 공간 처리 전략(Spatial Processing Strategy)을 도입하였다. Inception v2와 Inception v3는 연산 효율성을 더욱 향상시켰으며, Inception v4와 Inception-ResNet은 더욱 깊은 모듈형 구성(Modular Configuration)과 잔차 연결(Residual Connection)의 통합을 탐구하였다.

GoogLeNet은 사전 학습된 인셉션 모듈(Pretrained Inception Module)이 특화된 인식 작업(Specialized Recognition Task)에 적응할 수 있는 다중 스케일 시각 표현(Multi-Scale Visual Representation)을 제공하기 때문에 전이 학습(Transfer Learning)에서도 여전히 유용하다. 개발자는 기존 분류 계층을 작업별 예측 헤드(Task-Specific Prediction Head)로 대체하고 선택된 네트워크 단계(Network Stage)를 미세 조정(Fine-Tuning)할 수 있다. 이러한 접근 방식은 이미지 분류, 의료 영상 분석(Medical Image Analysis), 산업 검사(Industrial Inspection), 다양한 시각적 패턴(Visual Pattern)을 포함하는 기타 컴퓨터 비전(Computer Vision) 작업에 적용할 수 있다.

GoogLeNet은 연산적 이점에도 불구하고 이질적인 병렬 분기(Heterogeneous Parallel Branch)와 수동으로 구성된 채널 차원(Manually Configured Channel Dimension)을 통해 아키텍처 복잡성(Architectural Complexity)을 증가시킨다. 효율적인 인셉션 모듈을 설계하려면 분기 용량(Branch Capacity), 차원 축소 비율(Dimensionality Reduction Ratio), 공간적 호환성(Spatial Compatibility), 하드웨어 활용률(Hardware Utilization)을 신중하게 고려해야 한다. 이에 따라 후속 CNN 아키텍처들은 구현(Implementation), 최적화(Optimization), 배포(Deployment)를 단순화하는 더욱 표준화된 구성 블록(Standardized Building Block)과 연결 패턴을 탐구해 왔다.

엔지니어링 관점(Engineering Perspective)에서 GoogLeNet은 순수한 순차적 합성곱 아키텍처에서 모듈형 및 다중 분기 신경망 설계(Modular and Multi-Branch Neural Network Design)로 전환되는 중요한 발전 단계를 나타낸다. 다중 스케일 특징 추출, 병목 변환(Bottleneck Transformation), 채널 연결, 전역 평균 풀링, 보조 지도 학습(Auxiliary Supervision)의 통합은 아키텍처 혁신(Architectural Innovation)이 과도한 매개변수 증가(Parameter Growth) 없이 표현 용량을 향상시킬 수 있음을 보여준다. 이러한 원리들은 현대적인 CNN 백본(Modern CNN Backbone)과 자원 효율적인 컴퓨터 비전 시스템(Resource-Efficient Computer Vision System)에서도 지속적으로 중요한 영향을 미치고 있다.

## 05.05 ResNet [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

ResNet 또는 잔차 신경망(Residual Network)은 매우 깊은 신경망(Very Deep Neural Network)과 관련된 최적화 문제(Optimization Difficulty)를 해결하기 위해 잔차 학습(Residual Learning)을 도입한 기념비적인 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처이다. Microsoft Research의 Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun에 의해 개발된 ResNet은 2015년 연구 논문인 「이미지 인식을 위한 심층 잔차 학습(Deep Residual Learning for Image Recognition)」을 통해 소개되었으며, 이후 2016년 CVPR에서 발표되었다.

ResNet의 개발은 AlexNet, VGGNet, GoogLeNet과 같은 이전 합성곱 아키텍처(Convolutional Architecture)를 넘어서는 중요한 발전을 의미한다. 이러한 아키텍처들은 네트워크 깊이(Network Depth)를 증가시키는 것의 이점을 입증하였지만, 훨씬 더 깊은 신경망을 학습하는 것은 여전히 어려운 문제였다. ResNet은 정보(Information)와 기울기(Gradient)가 여러 계층에 걸쳐 더욱 효과적으로 전파될 수 있도록 하는 구조적 메커니즘(Structural Mechanism)을 도입하여 매우 깊은 합성곱 아키텍처의 실질적인 구현을 가능하게 하였다.

ResNet이 해결하고자 하는 주요 문제 중 하나는 성능 저하 문제(Degradation Problem)로, 네트워크 깊이를 증가시켰음에도 성능이 향상되는 대신 학습 오차(Training Error)가 증가하는 현상이다. 이러한 현상은 더욱 깊은 신경망이 학습 데이터셋(Training Dataset)에서도 낮은 성능을 나타낸다는 점에서 기존의 과적합(Overfitting)과 차이가 있다. 성능 저하 문제는 추가적인 계층이 이론적으로 신경망의 표현 용량(Representational Capacity)을 증가시키더라도 최적화 문제를 발생시킬 수 있음을 나타낸다.

성능 저하 문제는 얕은 신경망(Shallow Neural Network)에 추가적인 항등 변환(Identity Transformation)을 적용하여 구성한 더욱 깊은 신경망을 고려함으로써 이해할 수 있다. 원칙적으로 추가된 계층이 입력을 변경하지 않고 그대로 재현할 수 있다면, 더욱 깊은 신경망은 적어도 동일한 학습 성능(Training Performance)을 달성해야 한다. 그러나 기존의 순차적 합성곱 계층(Sequential Convolutional Layer)은 표준 기울기 기반 최적화 절차(Gradient-Based Optimization Procedure)를 통해 이러한 항등 매핑(Identity Mapping)을 학습하는 데 어려움을 겪을 수 있다.

ResNet은 연속적으로 쌓인 신경망 계층(Neural Network Layer)이 전체 목표 매핑(Desired Mapping)을 직접 근사하는 대신 잔차 변환(Residual Transformation)을 학습하도록 하는 잔차 학습(Residual Learning)을 도입하여 이러한 문제를 해결한다. 목표 변환(Desired Transformation)을 H(x)로 표현하면 잔차 함수(Residual Function)는 F(x) = H(x) − x로 정의된다. 최종 출력은 H(x) = F(x) + x로 구성되며, 이를 통해 신경망은 입력 표현(Input Representation)을 기준으로 필요한 변화량(Modification)을 학습할 수 있다.

ResNet의 핵심 아키텍처 구성 요소(Architectural Component)는 잔차 변환 분기(Residual Transformation Branch)와 지름길 연결(Shortcut Connection)을 포함하는 잔차 블록(Residual Block)이다. 잔차 분기(Residual Branch)는 합성곱 연산(Convolution Operation), 정규화(Normalization), 비선형 활성화(Nonlinear Activation)를 수행하는 반면, 지름길 연결은 입력을 블록의 출력으로 직접 전달한다. 두 표현은 원소별 덧셈(Element-Wise Addition)을 통해 결합되며, 이를 통해 이전에 추출된 정보가 더욱 깊은 특징 처리(Feature Processing) 과정에서도 지속적으로 활용될 수 있다.

항등 지름길 연결(Identity Shortcut Connection)은 추가적인 학습 가능한 매개변수(Trainable Parameter)를 도입하지 않고 정보를 전달하는 효율적인 메커니즘을 제공한다. 입력 텐서(Input Tensor)와 출력 텐서(Output Tensor)가 동일한 공간적 차원(Spatial Dimension)과 채널 수(Channel Count)를 가지는 경우, 입력은 잔차 분기의 출력에 직접 더해질 수 있다. 잔차 변환이 0에 가까워지면 블록은 항등 매핑을 근사할 수 있으며, 이를 통해 추가적인 계층이 유용한 표현(Useful Representation)을 더욱 쉽게 보존할 수 있다.

잔차 연결(Residual Connection)은 역전파(Backpropagation) 과정에서 기울기 전파(Gradient Propagation)도 개선한다. 출력이 입력의 직접적인 기여분(Direct Contribution)을 포함하기 때문에 기울기는 모든 합성곱 변환(Convolutional Transformation)을 반드시 통과하지 않고도 지름길 연결을 통해 전달될 수 있다. 이러한 대안적인 전파 경로(Alternative Propagation Pathway)는 긴 비선형 연산(Nonlinear Operation)의 연속적인 적용과 관련된 최적화 문제를 감소시키는 데 도움이 되지만, 발생 가능한 모든 기울기 관련 문제(Gradient-Related Problem)를 완전히 제거하는 것은 아니다.

입력 텐서와 출력 텐서의 공간적 차원 또는 채널 수가 서로 다른 경우 직접적인 원소별 덧셈은 불가능하다. ResNet은 일반적으로 1 × 1 합성곱을 사용하여 구현되는 투영 지름길 연결(Projection Shortcut Connection)을 통해 이러한 문제를 해결한다. 이러한 투영(Projection)은 채널 차원(Channel Dimension)을 조정하고 필요한 경우 적절한 스트라이드 설정(Stride Setting)을 통해 공간 해상도(Spatial Resolution)를 조정함으로써 지름길 표현(Shortcut Representation)과 잔차 변환 분기의 출력 사이의 호환성(Compatibility)을 보장한다.

ResNet 아키텍처 계열(ResNet Architecture Family)은 ResNet-18, ResNet-34, ResNet-50, ResNet-101, ResNet-152를 포함하여 서로 다른 네트워크 깊이를 가진 여러 구성을 포함한다. 모델 이름의 숫자 접미사(Numerical Suffix)는 주 연산 경로(Main Computational Path)를 따라 가중치를 포함하는 계층의 관례적인 수를 나타낸다. 상대적으로 얕은 구성(Shallower Configuration)은 주로 기본 잔차 블록(Basic Residual Block)을 사용하는 반면, 더욱 깊은 구성(Deeper Configuration)은 연산 복잡도(Computational Complexity)와 매개변수 증가(Parameter Growth)를 제어하기 위해 병목 잔차 블록(Bottleneck Residual Block)을 사용한다.

ResNet-18과 ResNet-34에서 사용되는 기본 잔차 블록은 일반적으로 두 개의 3 × 3 합성곱 계층(Convolutional Layer)으로 구성된다. 각 합성곱에는 배치 정규화(Batch Normalization)가 적용되며, 기존 ResNet 설계에서는 첫 번째 정규화 연산 이후와 잔차 덧셈(Residual Addition) 이후에 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수가 적용된다. 이러한 상대적으로 단순한 구조는 정보 전파(Information Propagation)를 위한 직접적인 경로(Direct Pathway)를 유지하면서 효과적인 특징 변환(Feature Transformation)을 제공한다.

ResNet-50, ResNet-101, ResNet-152에서 사용되는 병목 잔차 블록은 각각 1 × 1, 3 × 3, 1 × 1 크기의 커널(Kernel)을 가진 세 개의 합성곱 계층으로 구성된다. 첫 번째 합성곱은 확장된 블록 표현(Expanded Block Representation)을 기준으로 채널 차원을 감소시키고, 두 번째 합성곱은 공간적 특징 추출(Spatial Feature Extraction)을 수행하며, 마지막 합성곱은 결과를 지름길 연결과 결합하기 전에 채널 차원을 복원하거나 확장한다.

병목 구성(Bottleneck Configuration)은 연산 비용이 높은 공간적 합성곱(Spatial Convolution)을 저차원 채널 표현(Lower-Dimensional Channel Representation)에서 수행함으로써 심층 잔차 신경망(Deep Residual Network)의 연산 비용(Computational Cost)을 상당히 감소시킨다. 예를 들어, 병목 블록(Bottleneck Block)은 256개의 입력 채널(Input Channel)을 64개의 중간 채널(Intermediate Channel)로 변환한 후 3 × 3 합성곱을 적용하고, 그 결과를 다시 256개의 채널로 확장할 수 있다. 이러한 전략은 매개변수 요구량(Parameter Requirement)의 과도한 증가 없이 더욱 깊은 신경망을 구현할 수 있도록 한다.

표준 ResNet 아키텍처는 일반적으로 224 × 224 픽셀의 공간적 차원을 가진 RGB 이미지(RGB Image)를 입력으로 전달받는다. 초기 처리 단계(Initial Processing Stage)는 64개의 출력 채널(Output Channel)과 2의 스트라이드(Stride)를 가진 7 × 7 합성곱을 적용하여 112 × 112 크기의 특징 맵(Feature Map)을 생성한다. 이후 2의 스트라이드를 가진 3 × 3 최대 풀링(Max Pooling) 연산은 잔차 처리(Residual Processing)가 시작되기 전에 공간 해상도를 56 × 56으로 감소시킨다.

ResNet은 잔차 블록을 일반적으로 conv2_x, conv3_x, conv4_x, conv5_x로 지정되는 네 개의 주요 처리 단계(Processing Stage)로 구성한다. 이러한 단계는 채널 용량(Channel Capacity)을 증가시키면서 공간 해상도를 점진적으로 감소시킨다. 표준 224 × 224 입력 이미지(Input Image)를 기준으로 각 단계의 출력 공간적 차원(Output Spatial Dimension)은 일반적으로 각각 56 × 56, 28 × 28, 14 × 14, 7 × 7이며, 이를 통해 계층적 시각 표현 학습(Hierarchical Visual Representation Learning)을 지원한다.

ResNet-50은 첫 번째 잔차 단계(Residual Stage)에 세 개의 병목 잔차 블록을 포함하며, 두 번째 단계에는 네 개, 세 번째 단계에는 여섯 개, 마지막 단계에는 세 개의 병목 잔차 블록을 포함한다. 각 단계에 대응하는 출력 채널 차원(Output Channel Dimension)은 각각 256, 512, 1,024, 2,048이다. 이러한 구성은 다양한 컴퓨터 비전 작업(Computer Vision Task)에서 네트워크 깊이, 표현 용량, 연산 요구사항(Computational Requirement), 실질적인 적용 가능성(Practical Applicability) 사이의 균형을 제공한다.

최종 잔차 단계(Final Residual Stage) 이후 ResNet은 전역 평균 풀링(Global Average Pooling, GAP)을 적용하여 공간적 특징 텐서(Spatial Feature Tensor)를 압축된 채널별 표현(Compact Channel-Wise Representation)으로 변환한다. ResNet-50에서 이러한 연산은 2,048개의 채널을 포함하는 7 × 7 특징 맵을 2,048차원의 특징 벡터(Feature Vector)로 변환한다. 마지막 완전 연결 분류 계층(Fully Connected Classification Layer)은 ImageNet 분류를 위한 1,000개의 출력 로짓(Output Logit)을 생성하며, 이전 CNN 아키텍처에서 사용된 대규모 은닉 분류기(Large Hidden Classifier)를 사용하지 않는다.

배치 정규화(Batch Normalization)는 잔차 신경망의 학습(Training)과 최적화(Optimization)에서 중요한 역할을 수행한다. 학습 과정에서 미니배치 통계(Mini-Batch Statistics)를 사용하여 중간 활성화값(Intermediate Activation)을 정규화함으로써 배치 정규화는 활성화 분포(Activation Distribution)를 조절하고 안정적인 최적화(Stable Optimization)를 지원한다. 잔차 연결 및 ReLU 활성화와의 통합은 심층 신경망이 효과적으로 학습할 수 있도록 하지만, 학습 특성(Training Behavior)은 여전히 배치 크기(Batch Size), 초기화(Initialization), 최적화 설정(Optimization Setting)에 의존한다.

ResNet은 2015년 ImageNet 대규모 시각 인식 대회(ImageNet Large Scale Visual Recognition Challenge, ILSVRC)에서 뛰어난 성능을 달성하였다. 잔차 신경망의 앙상블(Ensemble)은 약 3.57%의 상위 5개 분류 오차율(Top-5 Classification Error Rate)을 달성하여 이미지 분류 대회에서 우승하였다. 또한 기존 연구는 ImageNet에서 최대 152개의 계층을 포함하는 신경망을 성공적으로 학습할 수 있음을 입증하여 훨씬 더 깊은 합성곱 아키텍처의 실질적인 효과(Practical Effectiveness)를 확립하였다.

잔차 신경망은 증가된 네트워크 깊이에도 불구하고 상대적으로 효율적인 매개변수 구조(Parameter Structure)를 유지할 수 있다. 표준 ImageNet 구현에서 ResNet-18, ResNet-50, ResNet-152는 각각 약 1,170만 개, 2,560만 개, 6,020만 개의 학습 가능한 매개변수를 포함한다. 이러한 수치는 잔차 연결성(Residual Connectivity), 병목 변환(Bottleneck Transformation), 전역 평균 풀링이 VGGNet과 관련된 매개변수 오버헤드(Parameter Overhead) 없이 더욱 깊은 아키텍처(Architectural Depth)를 지원할 수 있음을 보여준다.

후속 연구(Subsequent Research)는 일반적으로 사전 활성화 ResNet(Pre-Activation ResNet) 또는 ResNet v2로 알려진 개선된 잔차 블록 설계(Residual Block Design)를 도입하였다. 이러한 구성에서는 배치 정규화와 활성화 함수(Activation Function)가 합성곱 연산 이전에 배치되며, 잔차 덧셈 직후에는 활성화 함수가 적용되지 않는다. 이러한 배열은 더욱 명확한 항등 전파 경로(Identity Propagation Pathway)를 형성하며, 매우 깊은 잔차 신경망에서 최적화 특성(Optimization Behavior)을 개선할 수 있다.

ResNet은 컴퓨터 비전(Computer Vision)의 전이 학습(Transfer Learning)에서 가장 널리 채택되는 사전 학습 백본(Pretrained Backbone) 중 하나가 되었다. 계층적 특징 표현(Hierarchical Feature Representation)은 이미지 분류(Image Classification), 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 인스턴스 분할(Instance Segmentation), 자세 추정(Pose Estimation)에 재사용될 수 있다. 개발자는 기존 분류 계층을 작업별 예측 헤드(Task-Specific Prediction Head)로 대체하거나 다중 스케일 처리 아키텍처(Multi-Scale Processing Architecture)와 통합하기 위해 중간 특징 맵(Intermediate Feature Map)을 추출하는 경우가 많다.

잔차 연결은 학습 가능성(Trainability)을 향상시키지만, 네트워크 깊이의 증가가 자동으로 우수한 성능이나 연산 효율성(Computational Efficiency)을 보장하는 것은 아니다. 더욱 깊은 잔차 신경망은 추가적인 산술 연산(Arithmetic Operation), 활성화 메모리(Activation Memory), 순차적 처리 시간(Sequential Processing Time)을 필요로 한다. 따라서 적절한 ResNet 구성을 선택하려면 인식 정확도(Recognition Accuracy), 추론 지연 시간(Inference Latency), 하드웨어 자원(Hardware Resource), 데이터셋 특성(Dataset Characteristic), 응용 분야별 배포 제약사항(Application-Specific Deployment Constraint)을 고려해야 한다.

잔차 학습 원리(Residual Learning Principle)는 Wide ResNet, ResNeXt, DenseNet 및 현대적인 합성곱 백본(Modern Convolutional Backbone)을 포함한 수많은 후속 아키텍처에 영향을 미쳤다. 잔차 연결은 트랜스포머 아키텍처(Transformer Architecture), 생성 모델(Generative Model), 기타 딥러닝 시스템(Deep Learning System)에서도 핵심 구성 요소(Fundamental Component)가 되었다. 이러한 광범위한 채택은 효과적인 정보 전파와 최적화 친화적 연결성(Optimization-Friendly Connectivity)이 합성곱 이미지 인식(Convolutional Image Recognition)을 넘어 필수적인 아키텍처 고려사항(Architectural Consideration)임을 보여준다.

엔지니어링 관점(Engineering Perspective)에서 ResNet은 네트워크 깊이, 기울기 전파, 아키텍처 연결성(Architectural Connectivity), 연산 효율성 사이의 관계를 이해하기 위한 중요한 기반을 제공한다. 모듈형 잔차 블록(Modular Residual Block)은 체계적인 구현(Systematic Implementation), 실험(Experimentation), 아키텍처 수정(Architectural Modification)을 지원한다. 잔차 학습에 대한 이해는 개발자가 표현 용량과 실질적인 연산 및 배포 요구사항(Computational and Deployment Requirement) 사이의 균형을 유지하면서 더욱 깊고 학습하기 용이한 신경망을 구축할 수 있도록 한다.

## 05.06 DenseNet [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

DenseNet 또는 밀집 연결 합성곱 신경망(Densely Connected Convolutional Network)은 특징 재사용(Feature Reuse), 정보 전파(Information Propagation), 매개변수 효율성(Parameter Efficiency)을 향상시키기 위해 밀집 연결성(Dense Connectivity)을 도입한 고전적인 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처이다. Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger에 의해 개발된 DenseNet은 2016년 연구 논문인 「밀집 연결 합성곱 신경망(Densely Connected Convolutional Networks)」을 통해 소개되었으며, 이후 2017년 CVPR에서 발표되었다.

DenseNet의 개발은 ResNet이 도입한 연결성 기반 아키텍처 혁신(Connectivity-Based Architectural Innovation)의 추가적인 발전을 의미한다. ResNet이 잔차 연결(Residual Connection)을 사용하여 입력 표현(Input Representation)과 학습된 변환(Learned Transformation)을 원소별 덧셈(Element-Wise Addition)을 통해 결합하는 반면, DenseNet은 채널 연결(Channel Concatenation)을 통해 밀집 블록(Dense Block) 내부의 각 계층을 모든 이전 계층에 연결한다. 이러한 연결 패턴(Connectivity Pattern)은 신경망 전반에서 더욱 광범위한 정보 공유(Information Sharing)를 가능하게 한다.

기존의 순차적 합성곱 아키텍처(Sequential Convolutional Architecture)는 모든 중간 표현(Intermediate Representation)을 명시적으로 보존하지 않고 특징 표현(Feature Representation)을 하나의 계층에서 다음 계층으로 전달한다. 네트워크 깊이(Network Depth)가 증가함에 따라 이전 계층에서 추출된 유용한 정보는 후속 처리 단계(Processing Stage)에서 직접적으로 접근하기 어려워질 수 있다. DenseNet은 계층 사이에 직접 연결(Direct Connection)을 구축하여 이러한 한계를 해결하며, 더욱 깊은 변환 과정에서 이전에 생성된 특징을 반복적으로 재구성하지 않고 접근할 수 있도록 한다.

DenseNet의 기본 원리(Fundamental Principle)는 각 계층이 동일한 밀집 블록 내부의 모든 이전 계층에서 생성된 특징 맵(Feature Map)을 연결한 결과를 입력으로 전달받는 것이다. l번째 계층의 출력을 x_l로 표현하면, 해당 변환은 x_l = H_l([x_0, x_1, \..., x\\_(l−1)])로 나타낼 수 있다. 여기에서 H_l은 복합 비선형 변환(Composite Nonlinear Transformation)을 나타내며, 대괄호 내부의 표현은 이전 특징 맵의 채널별 연결(Channel-Wise Concatenation)을 의미한다.

동일한 채널 차원(Channel Dimension)을 가진 텐서(Tensor)로 특징 표현을 결합하는 잔차 덧셈(Residual Addition)과 달리, 밀집 연결(Dense Concatenation)은 이전 계층에서 생성된 개별 채널(Individual Channel)을 보존한다. 결과적으로 각각의 후속 계층은 저수준 특징(Low-Level Feature), 중간 수준 특징(Intermediate-Level Feature), 고수준 특징(High-Level Feature)을 선택적으로 활용할 수 있다. 이러한 메커니즘은 상호 보완적 특징 추출(Complementary Feature Extraction)을 촉진하고 서로 다른 신경망 계층에서 유사한 표현을 반복적으로 학습해야 하는 필요성을 감소시킨다.

밀집 연결성은 각 밀집 블록 내부에 수많은 직접적인 정보 전파 경로(Information Propagation Pathway)를 생성한다. L개의 변환 계층(Transformation Layer)을 포함하는 블록은 블록 입력으로부터의 연결을 포함할 경우 L(L + 1)/2개의 직접 연결을 형성한다. 이러한 연결 패턴은 블록 깊이(Block Depth)에 따라 이차적으로 증가하지만, 개별 변환은 상대적으로 좁은 채널 구조를 유지할 수 있으므로 학습 가능한 매개변수(Trainable Parameter)의 비례적인 증가 없이 상당한 특징 재사용을 가능하게 한다.

DenseNet의 핵심 아키텍처 구성 요소(Architectural Component)는 일정한 공간 해상도(Spatial Resolution)에서 작동하는 여러 개의 밀집 연결 합성곱 계층(Densely Connected Convolutional Layer)을 포함하는 밀집 블록이다. 각 계층은 누적된 특징 텐서(Accumulated Feature Tensor)를 입력으로 전달받아 상대적으로 적은 수의 추가 특징 맵(Additional Feature Map)을 생성한다. 새롭게 생성된 이러한 특징은 기존 표현(Existing Representation)과 연결되며, 블록 전체에 걸쳐 채널 차원을 점진적으로 증가시킨다.

DenseNet의 중요한 하이퍼파라미터(Hyperparameter)는 일반적으로 k로 표현되는 성장률(Growth Rate)이다. 성장률은 밀집 블록 내부의 각 계층에서 새롭게 생성되는 특징 채널(Feature Channel)의 수를 결정한다. 계층마다 수백 개의 출력 채널(Output Channel)을 생성할 수 있는 기존 CNN 아키텍처와 달리, DenseNet은 각 계층이 이전 변환에서 생성된 특징에 직접 접근할 수 있기 때문에 상대적으로 작은 성장률을 사용하는 경우가 많다.

밀집 블록이 k_0개의 채널을 포함하는 초기 특징 텐서(Initial Feature Tensor)를 입력으로 전달받는 경우, l번째 변환 계층의 입력은 k_0 + k(l − 1)개의 채널을 포함한다. L개의 계층을 통과한 이후 블록은 k_0 + kL개의 출력 채널을 생성한다. 이러한 예측 가능한 채널 확장(Predictable Channel Expansion)은 표현 용량(Representational Capacity), 매개변수 요구량(Parameter Requirement), 중간 특징 텐서(Intermediate Feature Tensor)의 차원 구조(Dimensional Structure)를 제어하기 위한 체계적인 메커니즘을 제공한다.

표준 DenseNet 변환(Standard DenseNet Transformation)은 일반적으로 배치 정규화(Batch Normalization), 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화, 3 × 3 합성곱(Convolution)으로 구성된다. 이러한 사전 활성화 구성(Pre-Activation Configuration)은 공간적 특징 추출(Spatial Feature Extraction)을 수행하기 전에 누적된 입력 표현을 정규화하고 활성화한다. 각각의 변환은 k개의 새로운 특징 맵을 생성하며, 이러한 특징 맵은 이전에 추출된 표현을 대체하는 대신 기존 특징 텐서와 연결된다.

연산 효율성(Computational Efficiency)을 향상시키기 위해 DenseNet은 3 × 3 합성곱 이전에 병목 계층(Bottleneck Layer)을 도입한다. 병목 변환(Bottleneck Transformation)은 일반적으로 배치 정규화, ReLU 활성화, 1 × 1 합성곱을 적용하여 성장률의 네 배에 해당하는 채널을 포함하는 중간 표현(Intermediate Representation)을 생성한다. 이후 추가적인 정규화(Normalization), 활성화(Activation), 3 × 3 합성곱을 통해 연결에 사용되는 최종 k개의 출력 채널을 생성한다.

병목 구성(Bottleneck Configuration)은 누적된 특징 텐서가 수백 개의 채널을 포함할 수 있는 더욱 깊은 밀집 블록에서 특히 중요한 가치를 가진다. 연산 비용이 높은 3 × 3 합성곱의 입력 채널 수(Input Channel Count)를 제한함으로써, 이전에 배치된 1 × 1 변환은 산술 연산(Arithmetic Operation)과 매개변수 요구량을 감소시킨다. 이러한 병목 변환을 포함하는 DenseNet 구성은 일반적으로 DenseNet-B로 지정된다.

밀집 연결은 호환 가능한 공간적 차원(Spatial Dimension)을 필요로 하기 때문에 DenseNet은 연속적인 밀집 블록 사이에 전이 계층(Transition Layer)을 도입한다. 전이 계층은 일반적으로 배치 정규화, ReLU 활성화, 1 × 1 합성곱, 2의 스트라이드(Stride)를 가진 2 × 2 평균 풀링(Average Pooling) 연산으로 구성된다. 이러한 연산은 정보가 다음 밀집 처리 단계(Dense Processing Stage)에 입력되기 전에 채널 차원을 제어하고 공간 해상도를 감소시킨다.

DenseNet은 추가적으로 전이 계층 내부의 채널 차원을 조절하기 위해 일반적으로 세타(Theta)로 표현되는 압축 계수(Compression Factor)를 사용한다. 밀집 블록이 m개의 출력 채널을 생성하는 경우, 전이 계층은 이러한 표현을 세타와 m을 곱한 값의 정수 부분에 해당하는 채널 수로 감소시킬 수 있다. 0.5의 압축 계수는 채널 수를 약 절반으로 감소시키며, 과도한 특징 텐서 확장(Feature Tensor Expansion)을 방지하는 데 도움이 된다.

채널 압축(Channel Compression)을 포함하는 DenseNet 구성은 DenseNet-C로 지정되며, 병목 변환과 압축을 결합한 아키텍처는 DenseNet-BC로 알려져 있다. 이러한 메커니즘은 점진적으로 확장되는 특징 표현과 관련된 연산 및 메모리 요구사항(Computational and Memory Requirement)을 제어함으로써 밀집 연결성을 보완한다. 널리 사용되는 ImageNet DenseNet 아키텍처는 일반적으로 32 이상의 성장률을 가진 DenseNet-BC 구성을 채택한다.

DenseNet 아키텍처 계열(DenseNet Architecture Family)은 DenseNet-121, DenseNet-169, DenseNet-201, DenseNet-264를 포함하여 서로 다른 네트워크 깊이를 가진 여러 구성을 포함한다. 이러한 구성은 주로 각 밀집 블록에 분포된 변환 계층의 수에서 차이가 있다. 계층 수의 증가는 추가적인 특징 추출(Feature Extraction)과 특징 재사용을 가능하게 하지만, 연산 요구사항(Computational Requirement)과 중간 활성화 저장 공간(Intermediate Activation Storage)도 증가시킨다.

표준 ImageNet DenseNet 아키텍처는 일반적으로 224 × 224 픽셀의 공간적 차원을 가진 RGB 이미지(RGB Image)를 입력으로 전달받는다. 초기 처리 단계(Initial Processing Stage)는 2의 스트라이드를 가진 7 × 7 합성곱을 적용한 후 정규화, 활성화, 3 × 3 최대 풀링(Max Pooling) 연산을 수행한다. 이러한 연산은 공간 해상도를 56 × 56으로 감소시키고 후속 밀집 처리 단계를 위한 초기 특징 표현(Initial Feature Representation)을 구축한다.

DenseNet-121은 각각 여섯 개, 열두 개, 스물네 개, 열여섯 개의 병목 변환 계층(Bottleneck Transformation Layer)을 포함하는 네 개의 밀집 블록으로 구성된다. 32의 성장률과 0.5의 압축 계수를 사용하여 이러한 블록은 점진적으로 풍부해지는 특징 표현을 생성하며, 전이 계층은 공간 해상도를 감소시킨다. 네 개의 밀집 블록은 각각 56 × 56, 28 × 28, 14 × 14, 7 × 7의 공간 해상도에서 작동한다.

DenseNet-121의 최종 밀집 블록(Final Dense Block)은 1,024개의 채널을 포함하는 특징 텐서를 생성한다. 배치 정규화와 ReLU 활성화 이후 전역 평균 풀링(Global Average Pooling, GAP)은 공간적 표현(Spatial Representation)을 1,024차원의 특징 벡터(Feature Vector)로 변환한다. 마지막 완전 연결 분류 계층(Fully Connected Classification Layer)은 ImageNet 객체 범주(Object Category)에 대응하는 1,000개의 출력 로짓(Output Logit)을 생성하며, 이전 CNN 아키텍처에서 사용되었던 대규모 은닉 완전 연결 계층(Hidden Fully Connected Layer)을 사용하지 않는다.

DenseNet은 각 변환 계층이 해당 밀집 블록 내부의 후속 계층에 직접 연결되기 때문에 개선된 기울기 전파(Gradient Propagation)를 제공한다. 역전파(Backpropagation) 과정에서 기울기(Gradient)는 상대적으로 짧은 여러 연산 경로(Computational Pathway)를 통해 이전 변환 계층에 도달할 수 있다. 이러한 연결성은 암묵적 심층 지도 학습(Implicit Deep Supervision)의 한 형태를 제공하며, 별도로 연결된 보조 분류 헤드(Auxiliary Classification Head)를 필요로 하지 않고 중간 계층이 유용한 표현을 학습하도록 유도한다.

특징 재사용은 DenseNet의 또 다른 중요한 장점이다. 이전에 생성된 특징 맵에 지속적으로 직접 접근할 수 있기 때문에 후속 계층은 기존 시각적 패턴(Visual Pattern)을 재구성하는 대신 상호 보완적 정보(Complementary Information)를 추출하는 데 집중할 수 있다. 이러한 특성은 매개변수 효율성을 지원하며, 신경망이 특징 계층 구조(Feature Hierarchy)의 여러 수준에 걸쳐 공유된 표현(Shared Representation)을 활용하도록 유도함으로써 일반화(Generalization) 성능을 향상시킬 수 있다.

DenseNet은 이전의 여러 합성곱 아키텍처와 비교하여 상당한 매개변수 효율성을 보여준다. 표준 ImageNet 구현에서 DenseNet-121, DenseNet-169, DenseNet-201은 각각 약 800만 개, 1,410만 개, 2,000만 개의 학습 가능한 매개변수를 포함한다. 이러한 상대적으로 간결한 매개변수 구조(Compact Parameter Structure)는 광범위한 특징 재사용이 합성곱 변환(Convolutional Transformation)의 과도한 중복(Duplication) 없이 심층 시각 표현 학습(Deep Visual Representation Learning)을 지원할 수 있음을 보여준다.

DenseNet은 매개변수 효율성에도 불구하고 중간 특징 맵(Intermediate Feature Map)이 후속 계층에서 지속적으로 접근 가능한 상태로 유지되어야 하기 때문에 상당한 활성화 메모리 요구사항(Activation Memory Requirement)을 발생시킬 수 있다. 반복적인 연결(Concatenation), 정규화, 특징 텐서 확장은 학습(Training)과 추론(Inference) 과정에서 메모리 할당(Memory Allocation)과 데이터 이동(Data Movement)을 증가시킬 수 있다. 메모리 효율적인 구현(Memory-Efficient Implementation)은 활성화 체크포인팅(Activation Checkpointing), 공유 메모리 전략(Shared Memory Strategy), 중간 변환의 선택적 재계산(Selective Recomputation)을 통해 이러한 요구사항을 완화할 수 있다.

DenseNet은 이미지 분류(Image Classification), 의료 영상 분석(Medical Image Analysis), 산업용 시각 검사(Industrial Visual Inspection), 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation)에서 전이 학습(Transfer Learning)을 위한 사전 학습 백본(Pretrained Backbone)으로 널리 활용되어 왔다. 여러 네트워크 깊이에 걸쳐 특징을 보존하는 특성은 세밀한 시각 정보(Fine-Grained Visual Information)와 고수준 의미적 표현(High-Level Semantic Representation)이 모두 예측 정확도(Prediction Accuracy)에 기여하는 경우 특히 유용하다. 그러나 실질적인 적합성(Practical Suitability)은 데이터셋 특성(Dataset Characteristic)과 배포 자원(Deployment Resource)에 의존한다.

엔지니어링 관점(Engineering Perspective)에서 DenseNet은 연결성과 특징 재사용을 네트워크 깊이 및 너비(Network Width)와 함께 근본적인 설계 고려사항(Fundamental Design Consideration)으로 다루는 중요한 아키텍처 원리(Architectural Principle)를 확립하였다. 밀집 블록, 성장률, 병목 변환, 전이 계층, 채널 압축의 통합은 정교하게 구성된 정보 공유가 학습 가능성(Trainability)과 매개변수 효율성을 향상시키는 동시에 서로 다른 연산 및 메모리 상충 관계(Computational and Memory Trade-Off)를 발생시킬 수 있음을 보여준다.

## 05.07 SqueezeNet and MobileNet v1 [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

SqueezeNet과 MobileNet v1은 심층 시각 인식 시스템(Deep Visual Recognition System)의 자원 요구사항(Resource Requirement)을 감소시키기 위해 설계된 경량 합성곱 신경망(Lightweight Convolutional Neural Network, CNN) 아키텍처이다. 주로 분류 정확도(Classification Accuracy)와 네트워크 깊이(Network Depth)의 증가를 강조했던 이전 아키텍처와 달리, 이러한 모델은 모델 크기(Model Size), 연산 복잡도(Computational Complexity), 하드웨어 자원(Hardware Resource)과 관련된 제약 조건에서 경쟁력 있는 인식 성능(Recognition Performance)을 달성하기 위한 아키텍처 전략(Architectural Strategy)을 도입하였다.

SqueezeNet은 Forrest Iandola와 그의 동료들에 의해 2016년 연구 논문인 「50배 적은 매개변수와 0.5MB 미만의 모델 크기로 AlexNet 수준의 정확도 달성(SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and less than 0.5MB model size)」을 통해 소개되었다. 주요 목적은 합성곱 신경망이 상당히 적은 수의 학습 가능한 매개변수(Trainable Parameter)를 사용하면서 AlexNet과 유사한 분류 정확도를 달성할 수 있음을 입증하여 모델 저장 공간(Model Storage)과 통신 요구사항(Communication Requirement)을 감소시키는 것이었다.

MobileNet v1은 Google의 Andrew Howard와 그의 동료들에 의해 2017년 연구 논문인 「모바일 비전 응용을 위한 효율적인 합성곱 신경망(MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications)」을 통해 소개되었다. 주요 목적은 기존 합성곱 연산(Convolutional Operation)을 연산 효율적인 깊이별 분리 합성곱(Depthwise Separable Convolution)으로 대체하고 구성 가능한 모델 스케일링 메커니즘(Configurable Model Scaling Mechanism)을 도입하여 모바일 및 임베디드 장치(Mobile and Embedded Device)에서 효율적인 시각 인식(Visual Recognition)을 가능하게 하는 것이었다.

SqueezeNet의 아키텍처 설계 철학(Architectural Philosophy)은 합성곱 특징 추출(Convolutional Feature Extraction)에 필요한 매개변수 수를 감소시키는 것을 기반으로 한다. 이러한 설계는 적절한 경우 3 × 3 합성곱을 1 × 1 합성곱으로 대체하고, 연산 비용이 높은 공간적 합성곱(Spatial Convolution)에 전달되는 입력 채널(Input Channel)의 수를 감소시키며, 중간 특징 처리(Intermediate Feature Processing) 과정에서 더 큰 활성화 맵(Activation Map)을 유지하기 위해 공간적 다운샘플링(Spatial Downsampling)을 지연시키는 것을 강조한다.

SqueezeNet의 핵심 아키텍처 구성 요소(Architectural Component)는 압축 계층(Squeeze Layer)과 확장 계층(Expand Layer)으로 구성되는 파이어 모듈(Fire Module)이다. 압축 계층은 1 × 1 합성곱 필터(Convolutional Filter)를 사용하여 입력 특징 텐서(Input Feature Tensor)를 더 적은 수의 채널을 포함하는 표현으로 변환한다. 이러한 압축된 표현(Compressed Representation)은 이후 확장 계층 내부의 병렬 합성곱 연산(Parallel Convolutional Operation)을 통해 처리되어 더욱 풍부한 시각적 특징(Visual Feature)을 생성한다.

파이어 모듈의 확장 계층은 1 × 1 합성곱 필터와 3 × 3 합성곱 필터를 결합한다. 1 × 1 필터는 상대적으로 적은 매개변수 요구량(Parameter Requirement)으로 채널별 특징 변환(Channel-Wise Feature Transformation)을 수행하는 반면, 3 × 3 필터는 인접한 특징값(Feature Value) 사이의 공간적 관계(Spatial Relationship)를 포착한다. 생성된 특징 맵(Feature Map)은 채널 차원(Channel Dimension)을 따라 연결(Concatenation)되며, 채널 수준 정보(Channel-Level Information)와 공간적 정보(Spatial Information)를 모두 포함하는 통합 출력 표현(Unified Output Representation)을 생성한다.

파이어 모듈의 매개변수 효율성(Parameter Efficiency)은 합성곱 커널 크기(Convolutional Kernel Size)와 채널 차원 사이의 관계에서 비롯된다. 동일한 입력 및 출력 채널 수(Input and Output Channel Count)를 기준으로 1 × 1 합성곱은 3 × 3 합성곱에 필요한 가중치(Weight)의 약 9분의 1만을 필요로 한다. 압축 계층을 통해 입력 채널 수를 감소시키면 후속 공간적 합성곱 연산에 필요한 매개변수 요구량을 더욱 감소시킬 수 있다.

예를 들어, 128개의 입력 채널을 전달받는 파이어 모듈은 16개의 출력 채널(Output Channel)을 포함하는 압축 계층과 각 커널 크기별로 64개의 필터를 포함하는 확장 계층을 사용할 수 있다. 편향 매개변수(Bias Parameter)를 제외하면 이러한 구성에는 12,288개의 가중치가 필요하다. 반면, 128개의 입력 채널을 128개의 출력 채널로 직접 변환하는 기존 3 × 3 합성곱에는 147,456개의 가중치가 필요하며, 이는 파이어 모듈을 통해 달성할 수 있는 상당한 매개변수 절감(Parameter Saving) 효과를 보여준다.

기존 SqueezeNet v1.0 아키텍처는 일반적인 합성곱 계층(Convolutional Layer)으로 시작하며, 이후 Fire2부터 Fire9까지 지정된 여덟 개의 파이어 모듈이 배치된다. 확장 필터(Expand Filter)의 수는 점차 복잡해지는 특징 표현(Feature Representation)을 지원하기 위해 일반적으로 연속적인 모듈에 걸쳐 증가한다. 최대 풀링(Max Pooling) 연산은 선택된 처리 단계(Processing Stage)에 분산되어 배치되며, 후속 변환에 필요한 충분한 시각적 정보를 보존하면서 공간 해상도(Spatial Resolution)를 점진적으로 감소시킨다.

SqueezeNet은 최종 1 × 1 합성곱 분류 계층(Convolutional Classification Layer)과 전역 평균 풀링(Global Average Pooling, GAP)을 사용함으로써 대규모 은닉 완전 연결 계층(Hidden Fully Connected Layer)을 제거한다. ImageNet 분류를 위해 최종 합성곱은 목표 객체 범주(Target Object Category)에 대응하는 1,000개의 특징 채널(Feature Channel)을 생성한다. 전역 평균 풀링은 이러한 공간적 특징 맵(Spatial Feature Map)을 분류 점수(Classification Score)로 변환하여 기존 완전 연결 분류기(Fully Connected Classifier)와 관련된 매개변수 오버헤드(Parameter Overhead)를 상당히 감소시킨다.

기존 SqueezeNet 아키텍처는 약 125만 개의 학습 가능한 매개변수를 포함하며, 이는 AlexNet의 약 6,000만 개 매개변수와 비교된다. 압축되지 않은 모델 가중치(Uncompressed Model Weight)는 32비트 부동소수점 값(32-Bit Floating-Point Value)으로 표현할 경우 약 5MB의 저장 공간을 필요로 한다. 가지치기(Pruning)와 가중치 양자화(Weight Quantization)를 포함하는 추가적인 모델 압축 기법(Model Compression Technique)은 상당한 정확도 저하(Accuracy Degradation) 없이 저장 공간 요구량(Storage Requirement)을 0.5MB 미만으로 감소시킬 수 있음을 입증하였다.

SqueezeNet은 상당한 매개변수 효율성을 달성하지만, 더 작은 모델이 반드시 비례적으로 빠른 추론(Inference)을 제공하는 것은 아니다. 지연된 공간적 다운샘플링 전략(Delayed Spatial Downsampling Strategy)은 상대적으로 큰 중간 특징 맵(Intermediate Feature Map)을 유지하기 때문에 활성화 메모리(Activation Memory)와 산술 연산(Arithmetic Operation)을 증가시킬 수 있다. 따라서 실질적인 실행 성능(Execution Performance)은 하드웨어 특성(Hardware Characteristic), 메모리 대역폭(Memory Bandwidth), 합성곱 구현(Convolutional Implementation), 추론 런타임(Inference Runtime)의 효율성에 의존한다.

MobileNet v1은 기존 합성곱을 두 개의 서로 다른 연산으로 분해하는 깊이별 분리 합성곱(Depthwise Separable Convolution)을 통해 연산 효율성(Computational Efficiency)을 향상시킨다. 깊이별 합성곱(Depthwise Convolution)으로 알려진 첫 번째 연산은 각 입력 채널에 대해 독립적으로 공간적 필터링(Spatial Filtering)을 수행한다. 점별 합성곱(Pointwise Convolution)으로 알려진 두 번째 연산은 1 × 1 합성곱 필터를 적용하여 채널 사이의 정보를 결합하고 새로운 특징 표현을 생성한다.

기존 합성곱(Conventional Convolution)은 공간적 특징 추출(Spatial Feature Extraction)과 채널 간 특징 통합(Cross-Channel Feature Integration)을 동시에 수행한다. K × K의 공간적 차원(Spatial Dimension)을 가진 커널(Kernel), M개의 입력 채널, N개의 출력 채널을 기준으로 합성곱은 편향을 제외하고 K²MN개의 가중치를 필요로 한다. H × W의 공간적 차원을 가진 출력 특징 맵(Output Feature Map)에 적용할 경우 연산 비용(Computational Cost)은 약 HWK²MN회의 곱셈-누산 연산(Multiply-Accumulate Operation)에 해당한다.

깊이별 분리 합성곱은 이러한 연산 역할(Computational Responsibility)을 깊이별 변환(Depthwise Transformation)과 점별 변환(Pointwise Transformation)으로 분리한다. 깊이 승수(Depth Multiplier)가 1이라고 가정하면 깊이별 합성곱은 K²M개의 가중치를 필요로 하며, 점별 합성곱은 MN개의 가중치를 필요로 한다. 결합된 연산 비용은 HW(K²M + MN)회의 곱셈-누산 연산이 되며, 동일한 공간적 차원과 채널 차원 조건에서 기존 합성곱과 비교하여 산술 연산 작업 부하(Arithmetic Workload)를 상당히 감소시킨다.

깊이별 분리 합성곱과 기존 합성곱 사이의 이론적 연산 비용 비율(Theoretical Computational Cost Ratio)은 1/N + 1/K²로 표현된다. 128개의 출력 채널을 가진 3 × 3 합성곱의 경우 이러한 비율은 약 0.119이며, 이는 곱셈-누산 연산량이 약 8.4분의 1로 감소하는 것에 해당한다. 그러나 실제 추론 가속(Inference Acceleration)은 대상 하드웨어(Target Hardware)에서 깊이별 합성곱과 점별 합성곱이 얼마나 효율적으로 구현되는지에 의존한다.

표준 MobileNet v1 아키텍처는 기존의 3 × 3 합성곱으로 시작하며, 이후 열세 개의 깊이별 분리 합성곱 블록(Depthwise Separable Convolutional Block)이 배치된다. 각각의 깊이별 합성곱과 점별 합성곱 이후에는 일반적으로 배치 정규화(Batch Normalization)와 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화가 적용된다. 선택된 깊이별 합성곱은 공간 해상도를 감소시키기 위해 2의 스트라이드(Stride)를 사용하며, 점별 합성곱은 채널 표현(Channel Representation)을 점진적으로 확장하거나 변환한다.

224 × 224 크기의 표준 RGB 입력 이미지(RGB Input Image)를 기준으로 MobileNet v1은 연속적인 합성곱 처리 단계(Convolutional Processing Stage)를 통해 공간 해상도를 점진적으로 감소시킨다. 최종 합성곱 표현(Final Convolutional Representation)은 일반적으로 7 × 7의 공간 해상도에서 1,024개의 채널을 포함한다. 전역 평균 풀링은 1,024차원의 특징 벡터(Feature Vector)를 생성하며, 이후 1,000개의 출력 유닛(Output Unit)을 포함하는 완전 연결 분류 계층(Fully Connected Classification Layer)을 통해 처리된다.

MobileNet v1은 신경망 전체의 채널 수를 제어하기 위해 일반적으로 알파(Alpha)로 표현되는 너비 승수(Width Multiplier)를 도입한다. 대표적인 너비 승수 값은 1.0, 0.75, 0.5, 0.25를 포함한다. 이러한 승수를 감소시키면 입력 및 출력 채널 차원이 모두 감소하며, 사용 가능한 하드웨어 자원에 따라 모델 용량(Model Capacity), 매개변수 요구량, 연산 복잡도를 조정하기 위한 체계적인 메커니즘(Systematic Mechanism)을 제공한다.

점별 합성곱의 연산 비용은 일반적으로 너비 승수의 제곱에 비례하여 감소하는 반면, 깊이별 합성곱의 연산 비용은 대략 선형적으로 감소한다. 점별 합성곱은 기존 MobileNet v1 아키텍처에서 대부분의 산술 연산을 차지하기 때문에 너비 승수를 감소시키면 전체 연산 요구사항(Overall Computational Requirement)을 상당히 감소시킬 수 있다. 그러나 과도한 감소는 인식 정확도(Recognition Accuracy)를 저하시킬 수 있다.

MobileNet v1에서 도입한 두 번째 스케일링 메커니즘(Scaling Mechanism)은 일반적으로 로(Rho)로 표현되는 해상도 승수(Resolution Multiplier)이다. 이러한 승수는 입력 이미지와 후속 특징 맵의 공간적 차원을 제어한다. 입력 해상도(Input Resolution)를 224 × 224에서 160 × 160 픽셀로 감소시키면 일반적으로 학습 가능한 합성곱 매개변수(Trainable Convolutional Parameter)의 수를 유지하면서 공간적 연산량(Spatial Computation)을 상당히 감소시킬 수 있으며, 자원 인식형 배포(Resource-Aware Deployment)를 위한 또 다른 메커니즘을 제공한다.

1.0의 너비 승수와 224 × 224의 입력 해상도를 가진 표준 MobileNet v1 구성(Standard MobileNet v1 Configuration)은 약 420만 개의 매개변수를 포함하며, 이미지당 약 5억 6,900만 회의 곱셈-덧셈 연산(Multiply-Add Operation)을 필요로 한다. 기존 연구에서는 약 70.6%의 ImageNet 상위 1개 분류 정확도(Top-1 Classification Accuracy)를 보고하였으며, 이는 인식 성능과 연산 효율성 사이의 실질적인 균형(Practical Balance)을 보여준다.

SqueezeNet과 MobileNet v1은 서로 다른 관점에서 경량 CNN 설계(Lightweight CNN Design)에 접근한다. SqueezeNet은 주로 채널 압축(Channel Compression)과 연산 비용이 낮은 합성곱 커널의 선택적 사용(Selective Use)을 통해 모델 크기를 감소시킨다. MobileNet v1은 주로 공간적 필터링과 채널 통합(Channel Integration)을 분리하여 산술 연산 복잡도(Arithmetic Complexity)를 감소시킨다. 이러한 아키텍처 차이(Architectural Difference)는 매개변수 효율성과 연산 효율성이 서로 관련되어 있지만 구별되는 최적화 목표(Optimization Objective)임을 보여준다.

두 아키텍처는 모바일 애플리케이션(Mobile Application), 임베디드 비전 장치(Embedded Vision Device), 산업 검사 시스템(Industrial Inspection System), 자율 로봇 플랫폼(Autonomous Robotic Platform)을 포함하는 자원 제약형 컴퓨터 비전 시스템(Resource-Constrained Computer Vision System)과 전이 학습(Transfer Learning)에 적용할 수 있다. 사전 학습된 합성곱 백본(Pretrained Convolutional Backbone)은 특화된 이미지 분류(Image Classification), 객체 검출(Object Detection), 분할(Segmentation) 작업에 적응할 수 있다. 모델 선택(Model Selection) 과정에서는 인식 정확도, 활성화 메모리, 추론 지연 시간(Inference Latency), 전력 소비량(Power Consumption), 하드웨어 연산자 지원(Hardware Operator Support)을 고려해야 한다.

엔지니어링 관점(Engineering Perspective)에서 SqueezeNet과 MobileNet v1은 후속 경량 신경망 아키텍처(Lightweight Neural Network Architecture)의 발전을 위한 중요한 기반을 확립하였다. 파이어 모듈, 채널 압축, 깊이별 분리 합성곱, 구성 가능한 스케일링(Configurable Scaling)은 아키텍처 변환(Architectural Transformation)이 신경망 가지치기(Network Pruning)나 학습 후 압축(Post-Training Compression)에만 의존하지 않고 자원 소비량(Resource Consumption)을 감소시킬 수 있음을 보여준다. 이러한 원리들은 현대적인 고효율 CNN(Modern Efficient CNN)과 엣지 인공지능 시스템(Edge Artificial Intelligence System)에서도 지속적으로 중요한 영향을 미치고 있다.
