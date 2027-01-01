**Volume 20. Convolutional Neural Networks**

# 06. Modern Backbones

## 06.00 Modern Backbone Design Principles

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

현대 합성곱 신경망 백본(Modern Convolutional Neural Network Backbone)은 다양한 컴퓨터 비전(Computer Vision) 작업에 강력하고 효율적이며 전이 가능한 시각적 표현(Transferable Visual Representation)을 제공하도록 설계된다. 주로 네트워크 깊이(Network Depth)를 증가시켜 이미지 분류 정확도(Image Classification Accuracy)를 향상시키는 데 집중했던 초기 CNN 아키텍처와 달리, 현대 백본은 표현 용량(Representational Capacity), 계산 효율성(Computational Efficiency), 확장성(Scalability), 배포 유연성(Deployment Flexibility)의 균형 잡힌 최적화를 강조한다.

백본(Backbone)은 딥러닝 아키텍처(Deep Learning Architecture)의 핵심 특징 추출 구성 요소(Feature Extraction Component)이다. 백본은 원본 입력 이미지(Raw Input Image)를 작업별 예측 모듈(Task-Specific Prediction Module)에서 처리할 수 있는 계층적 특징 표현(Hierarchical Feature Representation)으로 변환한다. 이미지 분류(Image Classification)에서는 이러한 표현이 범주 예측(Category Prediction)을 지원하며, 객체 탐지(Object Detection)와 분할(Segmentation)에서는 중간 특징 맵(Intermediate Feature Map)이 위치 추정(Localization)과 픽셀 수준 이해(Pixel-Level Understanding)에 필요한 공간적 및 의미적 정보를 제공한다.

현대 백본 설계의 가장 근본적인 원칙 중 하나는 계층적 특징 추출(Hierarchical Feature Extraction)이다. 초기 합성곱 단계(Convolutional Stage)는 경계(Edge), 기울기(Gradient), 색상(Color), 질감(Texture)과 같은 저수준 시각 패턴(Low-Level Visual Pattern)을 추출한다. 중간 단계에서는 이러한 패턴을 결합하여 더욱 복잡한 구조를 형성하며, 깊은 단계에서는 의미적 개념(Semantic Concept)과 객체 수준 정보(Object-Level Information)를 표현한다. 이러한 계층적 구성(Hierarchical Organization)을 통해 하나의 백본이 다양한 컴퓨터 비전 응용 분야를 지원할 수 있다.

현대 백본은 일반적으로 공간 해상도(Spatial Resolution)가 점진적으로 감소하고 채널 차원(Channel Dimensionality)이 증가하는 여러 단계로 계산 연산을 구성한다. 공간 다운샘플링(Spatial Downsampling)은 계산 요구량을 감소시키는 동시에 유효 수용 영역(Effective Receptive Field)을 확장한다. 채널 수를 증가시키면 깊은 계층에서 더욱 다양한 의미적 정보(Semantic Information)를 표현할 수 있으며, 이를 통해 공간적 세부 정보(Spatial Detail)와 표현 복잡성(Representational Complexity) 사이의 균형을 형성한다.

네트워크 깊이(Network Depth)는 여전히 중요한 아키텍처 설계 요소이지만, 현대 백본 설계에서는 단순히 계층 수를 증가시키는 것이 반드시 비례적인 성능 향상으로 이어지지는 않는다는 점을 인식한다. 과도한 깊이는 계산 지연 시간(Computational Latency)을 증가시키고 최적화(Optimization)를 어렵게 하며 중복 표현(Redundant Representation)을 발생시킬 수 있다. 효과적인 아키텍처는 특징 추출과 하위 작업 성능(Downstream Task Performance)에 대한 각 단계의 기여도를 고려하여 계산 자원(Computational Resource)을 배분한다.

네트워크 너비(Network Width)는 아키텍처 용량(Architectural Capacity)을 결정하는 또 다른 중요한 차원이다. 채널 수를 증가시키면 합성곱 계층(Convolutional Layer)이 더욱 다양한 시각적 특징(Visual Feature)을 동시에 학습할 수 있다. WideResNet과 같은 아키텍처는 극단적으로 깊은 구조를 사용하지 않고도 넓은 잔차 신경망(Wide Residual Network)을 통해 경쟁력 있는 성능을 달성할 수 있음을 보여준다. 그러나 과도한 너비는 매개변수 수(Parameter Count), 활성화 메모리(Activation Memory), 계산 요구량(Computational Requirement)을 증가시킨다.

잔차 학습(Residual Learning)은 현대 CNN 백본의 핵심적인 설계 원칙으로 지속적으로 활용되고 있다. 잔차 연결(Residual Connection)은 네트워크 블록(Network Block)이 전체 특징 매핑(Feature Mapping)을 재구성하는 대신 입력 표현(Input Representation)에 대한 상대적인 변환을 학습하도록 한다. 이러한 연결은 기울기 전파(Gradient Propagation)를 개선하고 최적화를 용이하게 하며, 더욱 안정적인 학습 동작(Training Behavior)을 갖는 깊은 아키텍처의 개발을 지원한다.

병목 구조(Bottleneck Structure)는 중간 특징 표현(Intermediate Feature Representation)의 차원을 제어함으로써 계산 효율성을 향상시킨다. 전통적인 잔차 병목 구조(Residual Bottleneck)는 계산 비용이 높은 공간 합성곱(Spatial Convolution)을 수행하기 전에 채널 차원을 축소하고 이후 출력 차원을 복원한다. 반면 MobileNetV2에서 도입된 역병목 구조(Inverted Bottleneck)는 중간 채널을 확장하고 효율적인 공간 필터링(Spatial Filtering)을 수행한 후, 결과 특징을 저차원 표현(Lower-Dimensional Representation)으로 투영한다.

깊이별 분리 합성곱(Depthwise Separable Convolution)은 효율적인 백본 설계의 주요 발전 중 하나이다. 이 방식은 일반적인 합성곱(Conventional Convolution)을 깊이별 공간 필터링(Depthwise Spatial Filtering)과 점별 채널 혼합(Pointwise Channel Mixing)으로 분해한다. 이러한 분리는 일반적인 구성에서 매개변수 수와 산술 연산량(Arithmetic Operation Count)을 크게 감소시키며, MobileNet과 EfficientNet 같은 아키텍처가 제한된 계산 예산(Computational Budget) 내에서도 우수한 표현 성능(Representational Performance)을 달성할 수 있도록 한다.

그룹 합성곱(Grouped Convolution)은 계산 구조(Computational Organization)를 개선하기 위한 또 다른 메커니즘을 제공한다. 모든 입력 채널(Input Channel)을 모든 출력 채널(Output Channel)에 연결하는 대신, 그룹 합성곱은 채널을 독립적인 계산 그룹(Computational Group)으로 분할한다. ResNeXt는 병렬 변환 그룹(Parallel Transformation Group)의 수를 나타내는 카디널리티(Cardinality)를 통해 이러한 원칙을 확장한다. 카디널리티는 기존의 네트워크 깊이와 너비를 넘어서는 추가적인 아키텍처 설계 차원(Architectural Design Dimension)을 제공한다.

채널 어텐션 메커니즘(Channel Attention Mechanism)은 현대 백본이 정보량이 높은 특징 채널(Informative Feature Channel)을 적응적으로 강조할 수 있도록 한다. 압축 및 활성화 모듈(Squeeze-and-Excitation Module)은 전역 풀링(Global Pooling)을 통해 공간 정보를 요약하고 채널별 가중 계수(Channel-Specific Weighting Coefficient)를 생성한다. 입력 이미지에 따라 특징 응답(Feature Response)을 재조정함으로써 이러한 메커니즘은 비교적 적은 추가 계산 요구량으로 표현 선택성(Representational Selectivity)을 향상시킨다.

활성화 함수(Activation Function)의 선택 역시 백본의 성능과 계산 효율성에 영향을 미친다. 전통적인 아키텍처는 일반적으로 정류 선형 유닛(Rectified Linear Unit, ReLU)을 사용하지만, 현대 아키텍처는 SiLU, GELU, Hard-Swish와 같은 활성화 함수를 빈번하게 활용한다. 이러한 활성화 함수는 서로 다른 비선형 변환 특성(Nonlinear Transformation Characteristic), 기울기 동작(Gradient Behavior), 하드웨어 실행 비용(Hardware Execution Cost)을 제공한다. 각 함수의 적합성은 최적화 요구사항과 배포 환경(Deployment Environment)에 따라 달라진다.

정규화 전략(Normalization Strategy)은 아키텍처 안정성(Architectural Stability) 및 학습 효율성(Training Efficiency)과 밀접하게 관련된다. 배치 정규화(Batch Normalization)는 전통적으로 합성곱 신경망에서 안정적인 최적화를 지원해 왔으며, ConvNeXt와 같은 아키텍처는 계층 정규화(Layer Normalization)를 활용한다. 정규화 없는 신경망(Normalizer-Free Network, NFNet)은 정교하게 제어된 잔차 스케일링(Residual Scaling), 가중치 표준화(Weight Standardization), 적응형 기울기 클리핑(Adaptive Gradient Clipping)을 통해 활성화 정규화(Activation Normalization)의 대안을 탐구한다.

수용 영역 설계(Receptive Field Design)는 백본이 국소적 정보(Local Information)와 더욱 넓은 공간적 정보(Broader Spatial Information)를 얼마나 효과적으로 통합할 수 있는지를 결정한다. 작은 합성곱 커널(Convolutional Kernel)은 국소적인 구조를 효율적으로 추출하며, 큰 커널은 개별 계층 내에서 공간적 상호작용(Spatial Interaction)을 확장한다. 현대 아키텍처는 큰 일반 합성곱에서 발생하는 전체 계산 비용을 부담하지 않으면서 문맥적 표현(Contextual Representation)을 개선하기 위해 더욱 큰 깊이별 합성곱 커널(Depthwise Convolutional Kernel)을 적극적으로 활용하고 있다.

아키텍처 스케일링(Architectural Scaling)은 현대 백본 개발의 핵심 원칙이다. EfficientNet은 네트워크 깊이, 채널 너비(Channel Width), 입력 이미지 해상도(Input Image Resolution)를 조화롭게 조정하는 복합 스케일링(Compound Scaling)을 도입하였다. 개별 아키텍처 차원을 독립적으로 확장하는 대신, 복합 스케일링은 계산 자원의 균형 잡힌 배분을 추구한다. 이러한 접근 방식은 서로 다른 정확도 및 효율성 요구사항을 충족하는 모델 계열(Model Family)의 구축을 지원한다.

RegNet은 아키텍처 설계 공간(Architectural Design Space)의 체계적인 탐색(Systematic Exploration)을 통해 백본 개발에 접근한다. 수동으로 선택된 계층 구성(Layer Configuration)에만 의존하는 대신, RegNet은 단계별 너비(Stage Width)와 네트워크 구조(Network Structure)를 결정하는 규칙적인 패턴을 설정한다. 이러한 방법론은 제약 조건이 적용되고 해석 가능한 아키텍처 설계 공간(Interpretable Architectural Design Space)을 통해 우수한 정확도와 계산 특성을 갖는 확장 가능한 신경망(Scalable Network)을 생성할 수 있음을 보여준다.

EfficientNetV2는 추론 성능(Inference Performance)뿐만 아니라 학습 속도(Training Speed)를 함께 고려함으로써 효율성 중심의 백본 설계(Efficiency-Oriented Backbone Design)를 확장한다. 이 아키텍처는 기존의 모바일 역병목 블록(Mobile Inverted Bottleneck Block)과 융합형 변형 구조(Fused Variant)를 결합하며, 특히 초기 네트워크 단계에서 융합형 구조를 활용한다. 이러한 설계는 이론적으로 계산 비용이 낮은 연산이 항상 최적의 하드웨어 활용률(Hardware Utilization)을 달성하는 것은 아니며, 실제 학습 효율성이 아키텍처 설계 결정에 반영되어야 한다는 점을 인식한다.

ConvNeXt는 기존 합성곱 아키텍처가 비전 트랜스포머(Vision Transformer)와 관련된 설계 원칙으로부터 어떻게 이점을 얻을 수 있는지를 보여준다. ConvNeXt는 개선된 단계 구성(Stage Configuration), 더욱 큰 깊이별 합성곱 커널, 역병목 구조, 현대화된 정규화 및 활성화 전략을 통해 잔차 신경망 구조(Residual Network Structure)를 현대화한다. 이러한 개발 과정은 아키텍처 구성 요소(Architectural Component)와 학습 방법론(Training Methodology)을 체계적으로 재검토할 경우 합성곱 신경망이 여전히 경쟁력을 유지할 수 있음을 보여준다.

CNN 백본과 비전 트랜스포머 백본(Vision Transformer Backbone)의 비교는 귀납적 편향(Inductive Bias)의 중요성을 강조한다. CNN은 국소성(Locality)과 공간적 가중치 공유(Spatial Weight Sharing)를 아키텍처 구조에 직접 통합하는 반면, 표준 비전 트랜스포머는 어텐션 메커니즘(Attention Mechanism)을 활용하여 이미지 토큰(Image Token) 사이의 관계를 모델링한다. 이러한 차이는 데이터 효율성(Data Efficiency), 공간적 표현(Spatial Representation), 계산 확장성(Computational Scaling), 특정 컴퓨터 비전 작업에 대한 적합성에 영향을 미친다.

계산 효율성(Computational Efficiency)은 여러 상호 보완적인 측정 지표(Complementary Metric)를 활용하여 평가해야 한다. 매개변수 수(Parameter Count)는 모델 저장 요구량(Model Storage Requirement)을 나타내며, 부동소수점 연산량(Floating-Point Operations, FLOPs)은 산술적 복잡성(Arithmetic Complexity)을 추정한다. 실제 추론 지연 시간(Inference Latency), 처리량(Throughput), 활성화 메모리(Activation Memory), 메모리 대역폭(Memory Bandwidth), 에너지 소비량(Energy Consumption)은 운영 성능(Operational Performance)에 대한 추가적인 정보를 제공한다. 이론적인 연산량이 적은 백본이 모든 하드웨어 플랫폼에서 반드시 더 빠르게 실행되는 것은 아니다.

하드웨어 인식 아키텍처 설계(Hardware-Aware Architecture Design)는 합성곱 연산이 프로세서(Processor), 메모리 시스템(Memory System), 추론 가속기(Inference Accelerator)와 어떻게 상호작용하는지를 고려한다. 깊이별 합성곱(Depthwise Convolution), 그룹 합성곱(Grouped Convolution), 점별 합성곱(Pointwise Convolution)은 서로 다른 계산 및 메모리 접근 특성(Memory Access Characteristic)을 나타낸다. 연산자 융합(Operator Fusion), 텐서 레이아웃(Tensor Layout), 수치 정밀도(Numerical Precision), 채널 정렬(Channel Alignment)은 GPU, 임베디드 프로세서(Embedded Processor), 특수 목적 AI 가속기(Specialized AI Accelerator)의 실행 효율성에 상당한 영향을 미칠 수 있다.

전이 가능성(Transferability)은 현대 백본의 또 다른 필수적인 특성이다. 대규모 시각 데이터셋(Large-Scale Visual Dataset)을 통해 사전 학습된 신경망(Pretrained Network)은 제한된 레이블 데이터(Labeled Data)를 보유한 하위 응용 작업(Downstream Application)에 재사용 가능한 표현(Reusable Representation)을 제공할 수 있다. 효과적인 백본 설계는 유용한 중간 특징(Intermediate Feature)을 보존하는 동시에 분류 헤드(Classification Head), 탐지 넥(Detection Neck), 분할 디코더(Segmentation Decoder), 기타 작업별 계산 모듈(Task-Specific Computational Module)과의 유연한 통합을 지원한다.

궁극적으로 현대 백본 설계(Modern Backbone Design)는 단순한 분류 정확도 경쟁이 아니라 다목적 공학 문제(Multi-Objective Engineering Problem)이다. EfficientNet, MobileNet, ResNeXt, WideResNet, RegNet, ConvNeXt, EfficientNetV2, NFNet은 아키텍처 용량(Architectural Capacity), 최적화 안정성(Optimization Stability), 계산 비용(Computational Cost), 실용적 활용성(Practical Usability) 사이의 균형을 달성하기 위한 서로 다른 접근 방식을 대표한다. 적절한 백본을 선택하기 위해서는 대상 데이터셋(Target Dataset), 응용 분야(Application), 하드웨어 환경(Hardware Environment)과 관련하여 이러한 설계 원칙을 종합적으로 이해해야 한다.

## 06.01 EfficientNet Family [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

EfficientNet은 예측 정확도(Predictive Accuracy)와 계산 효율성(Computational Efficiency) 사이의 균형을 효과적으로 달성하기 위해 개발된 합성곱 신경망 아키텍처 계열(Convolutional Neural Network Architecture Family)이다. 2019년 Mingxing Tan과 Quoc V. Le에 의해 소개된 EfficientNet은 네트워크 깊이(Network Depth), 채널 너비(Channel Width), 입력 이미지 해상도(Input Image Resolution)를 독립적으로 확장하는 대신 공동으로 조정함으로써 신경망을 확장하는 체계적인 접근 방식을 확립하였다.

전통적인 합성곱 신경망 아키텍처(Convolutional Neural Network Architecture)는 일반적으로 계층 수를 증가시키거나 개별 계층 내부의 채널 수를 확장함으로써 분류 성능(Classification Performance)을 향상시킨다. 이러한 접근 방식은 표현 용량(Representational Capacity)을 증가시킬 수 있지만, 계산 중복성(Computational Redundancy)과 비효율적인 자원 활용(Resource Utilization)을 초래할 수도 있다. EfficientNet은 통합 스케일링 전략(Unified Scaling Strategy) 아래 여러 아키텍처 차원(Architectural Dimension)을 조화롭게 조정함으로써 이러한 한계를 해결한다.

EfficientNet의 근본적인 원칙은 복합 스케일링(Compound Scaling)이며, 이는 네트워크 깊이, 너비, 입력 해상도가 모델 성능(Model Performance)에 영향을 미치는 상호 의존적인 요소라고 가정한다. 높은 해상도의 이미지(Higher-Resolution Image)는 더욱 많은 공간 정보(Spatial Information)를 포함하므로 복잡한 패턴을 추출하기 위한 충분한 네트워크 깊이와 다양한 시각적 특징(Visual Feature)을 표현하기 위한 충분한 채널 너비가 필요하다. 균형 잡힌 스케일링(Balanced Scaling)은 이러한 차원들이 상호 보완적으로 작용하도록 한다.

복합 스케일링은 네트워크의 전체적인 확장을 제어하기 위해 일반적으로 파이(Phi, φ)로 표현되는 복합 계수(Compound Coefficient)를 도입한다. 네트워크 깊이는 알파(Alpha, α)의 φ제곱, 채널 너비는 베타(Beta, β)의 φ제곱, 이미지 해상도는 감마(Gamma, γ)의 φ제곱에 따라 확장된다. 상수 α, β, γ는 이러한 세 가지 아키텍처 차원에 계산 자원(Computational Resource)이 어떻게 배분되는지를 결정한다.

일반적인 합성곱 신경망의 계산 비용(Computational Cost)은 네트워크 깊이에 대해서는 대략 선형적(Linear)으로 증가하며, 채널 너비와 이미지 해상도에 대해서는 각각 제곱에 비례하여 증가한다. 따라서 EfficientNet은 알파에 베타의 제곱과 감마의 제곱을 곱한 값이 약 2가 되도록 스케일링 계수(Scaling Coefficient)를 제한한다. 이러한 근사 조건(Approximation Condition)에서 복합 계수를 1만큼 증가시키면 계산 요구량(Computational Requirement)은 대략 두 배로 증가한다.

EfficientNet은 신경망 아키텍처 탐색(Neural Architecture Search, NAS)을 통해 개발된 EfficientNet-B0라는 기준 아키텍처(Baseline Architecture)에서 시작한다. 탐색 과정(Search Process)은 분류 정확도(Classification Accuracy)와 계산 복잡성(Computational Complexity)을 고려하여 합성곱 연산(Convolutional Operation), 채널 구성(Channel Configuration), 네트워크 단계(Network Stage)의 효율적인 조합을 식별하였다. 이후 EfficientNet-B0는 복합 스케일링을 통해 더욱 큰 모델 변형(Variant)을 구축하기 위한 아키텍처 기반(Architectural Foundation)으로 활용된다.

초기 EfficientNet 계열(EfficientNet Family)은 EfficientNet-B0부터 EfficientNet-B7까지 총 8개의 주요 모델 변형(Principal Variant)으로 구성된다. 이러한 모델은 서로 다른 계산 예산(Computational Budget)을 수용하기 위해 아키텍처 용량(Architectural Capacity)과 입력 해상도를 점진적으로 증가시킨다. 소형 모델은 특히 자원 제한형 응용 분야(Resource-Constrained Application)에 적합하며, 대형 모델은 높은 예측 정확도가 증가된 계산 및 메모리 요구량(Memory Requirement)을 정당화할 수 있는 응용 분야를 대상으로 한다.

EfficientNet-B0부터 EfficientNet-B7까지 적용되는 표준 입력 해상도(Standard Input Resolution)는 각 공간 차원(Spatial Dimension)을 기준으로 각각 224, 240, 260, 300, 380, 456, 528, 600픽셀이다. 이러한 구성은 입력 해상도의 증가가 네트워크 깊이 및 너비의 변화와 어떻게 조화롭게 이루어지는지를 보여준다. 실제 하위 응용 작업(Downstream Application)에서 사용되는 입력 해상도는 작업 요구사항(Task Requirement)과 하드웨어 제약 조건(Hardware Constraint)에 따라 달라질 수 있다.

EfficientNet의 주요 계산 구성 요소(Computational Building Block)는 일반적으로 MBConv로 약칭되는 모바일 역병목 합성곱(Mobile Inverted Bottleneck Convolution)이다. 이 구조는 MobileNetV2에서 유래하였으며, 채널 확장(Channel Expansion), 깊이별 합성곱(Depthwise Convolution), 채널 어텐션(Channel Attention), 점별 투영(Pointwise Projection)을 결합한다. MBConv 블록은 기존의 밀집 합성곱 구조(Dense Convolutional Structure)와 비교하여 상대적으로 낮은 계산 비용을 유지하면서 높은 표현력을 갖는 비선형 변환(Nonlinear Transformation)을 제공한다.

MBConv 블록 내부에서 입력 특징 표현(Input Feature Representation)은 일반적으로 1×1 크기의 커널(Kernel)을 사용하는 점별 합성곱(Pointwise Convolution)을 통해 확장된다. 확장된 표현(Expanded Representation)은 공간적 특징 추출(Spatial Feature Extraction)을 위한 추가적인 채널을 제공한다. 이후 깊이별 합성곱은 각 채널을 독립적으로 처리함으로써 공간 필터링(Spatial Filtering) 과정에서 모든 입력 채널과 출력 채널 사이의 밀집 상호작용(Dense Interaction)을 요구하지 않고도 공간적 패턴(Spatial Pattern)을 추출할 수 있도록 한다.

깊이별 공간 필터링(Depthwise Spatial Filtering)이 완료되면 또 다른 점별 합성곱이 확장된 특징 표현을 원하는 출력 차원(Output Dimensionality)으로 투영한다. 이러한 투영(Projection)은 일반적으로 후속 비선형 활성화(Nonlinear Activation)를 적용하지 않는 선형 변환(Linear Transformation)을 사용한다. 공간 차원과 채널 수가 호환되는 경우, 잔차 연결(Residual Connection)은 변환된 표현과 원래의 입력을 결합하여 안정적인 기울기 전파(Gradient Propagation)와 효율적인 특징 재사용(Feature Reuse)을 지원한다.

EfficientNet은 채널 수준 특징 선택(Channel-Level Feature Selection)을 개선하기 위해 MBConv 블록 내부에 압축 및 활성화 모듈(Squeeze-and-Excitation Module, SE Module)을 통합한다. 이러한 모듈은 전역 평균 풀링(Global Average Pooling)을 통해 공간 정보를 요약하고 학습된 변환(Learned Transformation)을 통해 적응형 채널 가중치(Adaptive Channel Weight)를 생성한다. 생성된 가중치는 개별 특징 채널(Feature Channel)을 재조정하여 정보량이 높은 시각적 패턴을 강조하는 동시에 관련성이 낮은 특징 응답(Feature Response)의 영향을 감소시킨다.

초기 EfficientNet 아키텍처는 스위시 활성화 함수(Swish Activation Function)를 사용하며, 이는 스케일링 매개변수(Scaling Parameter)가 1일 때 일반적으로 구현되는 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)과 동일하다. 정류 선형 유닛(Rectified Linear Unit, ReLU)과 달리 Swish는 일부 음수 활성화 값(Negative Activation Value)을 유지하는 부드러운 비선형 변환(Smooth Nonlinear Transformation)을 제공한다. 이러한 특성은 효과적인 기울기 전파를 지원하고 깊은 합성곱 아키텍처(Deep Convolutional Architecture)의 최적화 개선에 기여할 수 있다.

EfficientNet은 안정적인 학습(Stable Training)과 일반화(Generalization)를 지원하기 위해 배치 정규화(Batch Normalization) 및 정규화 기법(Regularization Technique)을 사용한다. 확률적 깊이(Stochastic Depth)는 일반적으로 잔차 분기(Residual Branch) 수준에서 드롭 커넥트(Drop Connect) 또는 드롭 패스(Drop Path)로 구현되며, 학습 과정에서 선택된 잔차 변환(Residual Transformation)을 무작위로 비활성화한다. 대형 EfficientNet 모델은 증가된 표현 용량으로 인해 다양성이 부족한 데이터셋에서 과적합(Overfitting)이 발생하기 쉬우므로 일반적으로 더욱 강력한 정규화가 필요하다.

EfficientNet의 계층적 구성(Hierarchical Organization)은 다양한 공간 해상도(Spatial Resolution)를 갖는 특징 맵(Feature Map)을 생성한다. 초기 단계는 상대적으로 상세한 공간 정보를 보존하고 기본적인 시각적 패턴을 추출하는 반면, 깊은 단계는 점차 추상화된 의미적 표현(Abstract Semantic Representation)을 생성한다. 이러한 다단계 구조(Multi-Stage Structure)를 통해 EfficientNet은 이미지 분류기(Image Classifier)뿐만 아니라 객체 탐지(Object Detection), 분할(Segmentation), 기타 컴퓨터 비전(Computer Vision) 작업을 위한 범용 백본(General-Purpose Backbone)으로도 기능할 수 있다.

전이 학습(Transfer Learning)은 EfficientNet 계열의 가장 중요한 실용적 활용 방식 중 하나이다. ImageNet과 같은 대규모 데이터셋(Large-Scale Dataset)에서 사전 학습된 모델(Pretrained Model)은 특수한 하위 작업(Specialized Downstream Task)에 재사용 가능한 시각적 표현(Reusable Visual Representation)을 제공할 수 있다. 기존 분류 헤드(Classification Head)를 교체하고 백본 계층(Backbone Layer)을 선택적으로 미세 조정(Selective Fine-Tuning)함으로써 개발자는 EfficientNet을 산업 검사(Industrial Inspection), 의료 영상(Medical Imaging), 농업 모니터링(Agricultural Monitoring), 로봇 공학(Robotics) 응용 분야에 적용할 수 있다.

EfficientNet은 우수한 이론적 효율성(Theoretical Efficiency)을 갖추고 있지만, 모든 하드웨어 플랫폼(Hardware Platform)에서 반드시 가장 낮은 추론 지연 시간(Inference Latency)을 제공하는 것은 아니다. 깊이별 합성곱과 채널 어텐션 연산은 특정 프로세서에서 제한적인 병렬 실행 효율성(Parallel Execution Efficiency)이나 증가된 메모리 접근 오버헤드(Memory Access Overhead)를 나타낼 수 있다. 따라서 실제 백본 평가(Backbone Evaluation)에서는 매개변수 수(Parameter Count)와 부동소수점 연산량(Floating-Point Operations, FLOPs)뿐만 아니라 측정된 지연 시간(Latency), 처리량(Throughput), 최대 메모리 사용량(Peak Memory Consumption), 에너지 효율성(Energy Efficiency)을 함께 고려해야 한다.

적절한 EfficientNet 모델 변형을 선택하기 위해서는 데이터셋 특성(Dataset Characteristic)과 운영 제약 조건(Operational Constraint)을 신중하게 고려해야 한다. 모델 크기(Model Size)와 입력 해상도를 증가시키면 미세한 시각적 패턴(Subtle Visual Pattern)의 인식 성능을 향상시킬 수 있지만, 학습 데이터(Training Data)가 제한적이거나 이미지 품질(Image Quality)이 충분하지 않은 경우 이러한 이점은 감소할 수 있다. 따라서 가장 적합한 정확도와 효율성 간의 절충점(Accuracy-Efficiency Trade-Off)을 식별하기 위해서는 일관된 학습 조건(Consistent Training Condition)에서 비교 실험(Comparative Experiment)을 수행하는 것이 필수적이다.

EfficientNetV2는 학습 효율성(Training Efficiency)과 실질적인 하드웨어 활용률(Practical Hardware Utilization)을 더욱 강조함으로써 기존 설계 철학(Design Philosophy)을 확장한다. EfficientNetV2는 선택된 네트워크 단계에 융합형 MBConv 블록(Fused MBConv Block)을 도입하고, 점진적 학습 전략(Progressive Learning Strategy)과 개선된 스케일링 구성(Scaling Configuration)을 적용한다. EfficientNetV2는 광범위한 EfficientNet 계보(EfficientNet Lineage)에 속하지만, 아키텍처 및 학습 방식의 개선을 통해 기존 B0--B7 계열과 차별화되며 초기 설계의 여러 실용적 한계(Practical Limitation)를 해결한다.

궁극적으로 EfficientNet 계열은 효과적인 합성곱 백본 설계(Convolutional Backbone Design)가 무분별한 아키텍처 확장(Architectural Expansion)이 아니라 계산 자원의 조화로운 배분(Coordinated Allocation of Computational Resources)에 의존한다는 점을 보여준다. 복합 스케일링(Compound Scaling), 역병목 구조(Inverted Bottleneck), 깊이별 분리 합성곱(Depthwise Separable Convolution), 채널 어텐션(Channel Attention), 체계적인 아키텍처 탐색(Systematic Architecture Search)의 통합은 현대 효율성 중심 신경망(Modern Efficiency-Oriented Neural Network)을 이해하고 적응 가능한 컴퓨터 비전 시스템(Adaptable Computer Vision System)을 개발하기 위한 기반을 제공한다.

## 06.02 MobileNet v2 v3 [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

MobileNetV2와 MobileNetV3는 모바일 장치(Mobile Device), 임베디드 시스템(Embedded System), 엣지 컴퓨팅 환경(Edge Computing Environment)을 위한 경량 합성곱 신경망(Lightweight Convolutional Neural Network) 설계의 중요한 발전을 대표한다. MobileNetV1에서 도입된 깊이별 분리 합성곱(Depthwise Separable Convolution)을 기반으로, 이러한 아키텍처는 더욱 정교한 아키텍처 설계 원칙(Architectural Design Principle)을 통해 계산 효율성(Computational Efficiency), 표현 용량(Representational Capacity), 실질적인 추론 성능(Practical Inference Performance)을 향상시킨다.

2018년에 소개된 MobileNetV2는 역잔차 구조(Inverted Residual Structure)와 선형 병목 구조(Linear Bottleneck)를 통해 기존 경량 합성곱 아키텍처(Lightweight Convolutional Architecture)의 여러 한계를 해결한다. MobileNetV1이 주로 일반적인 합성곱 연산(Convolutional Operation)을 분해하여 계산 복잡성(Computational Complexity)을 감소시키는 반면, MobileNetV2는 제한된 계산 예산(Computational Budget) 내에서 정보량이 높은 특징 표현(Informative Feature Representation)을 보존하기 위해 합성곱 블록(Convolutional Block)의 내부 구조를 재구성한다.

MobileNetV2의 기본 구성 요소(Fundamental Building Block)는 역잔차 블록(Inverted Residual Block)이다. 전통적인 잔차 병목 아키텍처(Residual Bottleneck Architecture)는 일반적으로 공간 합성곱(Spatial Convolution)을 수행하기 전에 채널 차원(Channel Dimensionality)을 축소하고 이후 원래의 차원을 복원한다. 반면 역잔차 블록은 저차원 입력 표현(Low-Dimensional Input Representation)을 고차원 중간 표현(Higher-Dimensional Intermediate Representation)으로 확장한 후 다시 압축된 출력 공간(Compact Output Space)으로 투영한다.

역잔차 블록의 확장 단계(Expansion Stage)는 일반적으로 1×1 크기의 커널(Kernel)을 사용하는 점별 합성곱(Pointwise Convolution)을 활용한다. 이 연산은 사전에 정의된 확장 비율(Expansion Ratio)에 따라 중간 특징 채널(Intermediate Feature Channel)의 수를 증가시킨다. MobileNetV2는 일반적으로 6의 확장 비율을 사용하며, 이를 통해 큰 입력 및 출력 특징 차원(Feature Dimensionality)을 요구하지 않으면서 후속 공간 필터링(Spatial Filtering)에 필요한 충분한 표현 용량을 제공한다.

채널 확장(Channel Expansion) 이후 깊이별 합성곱(Depthwise Convolution)은 개별 특징 채널에 공간 필터(Spatial Filter)를 독립적으로 적용한다. 공간 필터링과 채널 혼합(Channel Mixing)을 동시에 수행하는 일반적인 합성곱(Conventional Convolution)과 달리, 깊이별 합성곱은 공간 처리(Spatial Processing)와 채널 간 상호작용(Cross-Channel Interaction)을 분리한다. 이러한 분해(Decomposition)는 특히 중간 표현이 많은 채널을 포함하는 경우 산술적 복잡성(Arithmetic Complexity)과 매개변수 요구량(Parameter Requirement)을 크게 감소시킨다.

투영 단계(Projection Stage)는 또 다른 점별 합성곱을 사용하여 확장된 특징 표현(Expanded Feature Representation)을 원하는 출력 차원(Output Dimensionality)으로 축소한다. 확장 단계 및 깊이별 합성곱 단계와 달리, 투영 단계에서는 비선형 활성화 함수(Nonlinear Activation Function)를 적용하지 않는다. 이러한 선형 병목 구조는 저차원 특징 공간(Low-Dimensional Feature Space)에서 비선형 변환(Nonlinear Transformation)이 수행될 때 비가역적으로 손실될 수 있는 정보를 보존한다.

선형 병목 구조의 이론적 동기(Theoretical Motivation)는 특징 차원(Feature Dimensionality)과 정보 보존(Information Preservation) 사이의 관계와 관련된다. 비선형 활성화 함수는 압축된 표현(Compact Representation)에 적용될 경우 유용한 정보를 제거할 수 있다. MobileNetV2는 확장된 특징 공간(Expanded Feature Space)에서 비선형 변환을 수행하고 병목 출력(Bottleneck Output)에서 선형 투영(Linear Projection)을 유지함으로써 계산 비용(Computational Cost)을 제어하면서 의미 있는 표현(Meaningful Representation)을 보존하고자 한다.

MobileNetV2의 잔차 연결(Residual Connection)은 확장된 중간 특징 맵(Expanded Intermediate Feature Map)이 아니라 압축된 입력 및 출력 표현(Compact Input and Output Representation) 사이에서 작동한다. 두 표현의 공간 해상도(Spatial Resolution)와 채널 차원이 동일한 경우, 원래 입력은 변환된 출력(Transformed Output)에 직접 더해진다. 이러한 연결은 더욱 넓은 잔차 표현(Wider Residual Representation)을 유지하는 데 필요한 메모리 오버헤드(Memory Overhead)를 방지하면서 기울기 전파(Gradient Propagation)와 특징 재사용(Feature Reuse)을 촉진한다.

MobileNetV2는 일반적으로 확장 단계와 깊이별 합성곱 단계에서 ReLU6 활성화 함수(ReLU6 Activation Function)를 사용한다. ReLU6는 활성화 값(Activation Value)을 0부터 6까지의 범위로 제한하여 저정밀도 수치 계산(Reduced-Precision Numerical Computation)에 특히 유용한 범위 제한형 비선형 변환(Bounded Nonlinear Transformation)을 제공한다. 또한 최적화 안정성(Optimization Stability)을 개선하고 효율적인 학습(Efficient Training)을 지원하기 위해 합성곱 연산에 배치 정규화(Batch Normalization)를 통합한다.

2019년에 소개된 MobileNetV3는 하드웨어 인식 신경망 아키텍처 탐색(Hardware-Aware Neural Architecture Search), 자동화된 채널 최적화(Automated Channel Optimization), 개선된 활성화 함수(Improved Activation Function), 경량 어텐션 메커니즘(Lightweight Attention Mechanism)을 통합함으로써 MobileNetV2의 아키텍처 원칙을 확장한다. MobileNetV3의 개발은 계산 효율성의 지표로 이론적인 부동소수점 연산량(Floating-Point Operations, FLOPs)에만 의존하는 대신 모바일 프로세서(Mobile Processor)에서 측정된 실제 추론 지연 시간(Inference Latency)을 강조한다.

MobileNetV3의 아키텍처 개발 과정(Architecture Development Process)은 플랫폼 인식 신경망 아키텍처 탐색(Platform-Aware Neural Architecture Search)과 NetAdapt 알고리즘(NetAdapt Algorithm)을 결합한다. 신경망 아키텍처 탐색은 유망한 전체 네트워크 구성(Global Network Configuration)을 식별하며, NetAdapt는 측정된 하드웨어 성능(Hardware Performance)에 따라 개별 계층 구성(Individual Layer Configuration)을 점진적으로 조정한다. 이러한 결합은 아키텍처 설계 결정에 실제 실행 특성(Practical Execution Characteristic)과 응용 분야별 지연 시간 제약 조건(Application-Specific Latency Constraint)을 반영할 수 있도록 한다.

MobileNetV3의 주요 아키텍처 개선 사항 중 하나는 선택된 역잔차 블록에 압축 및 활성화 모듈(Squeeze-and-Excitation Module, SE Module)을 통합하는 것이다. 이러한 모듈은 전역 평균 풀링(Global Average Pooling)을 활용하여 공간 정보(Spatial Information)를 요약하고 적응형 채널 가중 계수(Adaptive Channel Weighting Coefficient)를 생성한다. 채널 재조정(Channel Recalibration)은 상대적으로 제한적인 추가 계산 복잡성만을 발생시키면서 정보량이 높은 특징 응답(Informative Feature Response)을 강조할 수 있도록 한다.

MobileNetV3는 또한 스위시 활성화 함수(Swish Activation Function)의 계산 효율적인 근사 함수(Computationally Efficient Approximation)로 하드 스위시(Hard-Swish)를 도입한다. 기존 Swish는 시그모이드 계산(Sigmoid Computation)을 요구하며, 이는 자원 제한형 프로세서(Resource-Constrained Processor)에서 추가적인 실행 비용(Execution Cost)을 발생시킬 수 있다. Hard-Swish는 시그모이드 구성 요소를 ReLU6 기반의 구간별 선형 근사(Piecewise Linear Approximation)로 대체하여 유용한 비선형 변환 특성(Nonlinear Transformation Characteristic)을 유지하면서 구현 복잡성(Implementation Complexity)을 감소시킨다.

Hard-Swish는 입력값에 3을 더한 값에 ReLU6를 적용하고, 그 결과를 6으로 나눈 후 원래 입력값과 곱하는 방식으로 정의된다. 이러한 수식 구성(Formulation)은 기본 산술 연산(Elementary Arithmetic Operation)과 범위 제한형 활성화 연산(Bounded Activation Operation)을 활용한 효율적인 구현을 가능하게 한다. MobileNetV3는 표현 성능(Representational Performance), 수치 계산 효율성(Numerical Efficiency), 실질적인 추론 지연 시간 사이의 균형을 달성하기 위해 서로 다른 네트워크 단계(Network Stage)에 Hard-Swish와 기존 ReLU를 선택적으로 적용한다.

MobileNetV3는 주로 MobileNetV3-Large와 MobileNetV3-Small이라는 두 가지 아키텍처 구성(Architectural Configuration)으로 제공된다. Large 모델은 중간 수준의 계산 제약 조건(Computational Constraint)에서 더욱 높은 예측 성능(Predictive Performance)을 요구하는 응용 분야를 대상으로 한다. 반면 Small 모델은 더욱 엄격한 지연 시간, 메모리 및 전력 예산(Power Budget)을 갖는 환경에 최적화되어 있다. 두 구성 모두 경량 합성곱 처리(Lightweight Convolutional Processing)의 기본 원칙을 유지한다.

MobileNetV3-Large와 MobileNetV3-Small 사이의 차이는 단순한 네트워크 너비(Network Width) 또는 깊이(Network Depth)의 변화를 넘어선다. 각 구성은 독립적으로 최적화된 블록 배열(Block Arrangement), 확장 비율, 채널 차원, 활성화 함수, 어텐션 모듈(Attention Module)을 통합한다. 이러한 접근 방식은 서로 다른 계산 예산이 근본적으로 상이한 아키텍처 자원 배분 전략(Architectural Resource Allocation Strategy)을 요구할 수 있다는 설계 원칙을 반영한다.

MobileNet 아키텍처는 네트워크 전체의 채널 수를 조정하는 너비 승수(Width Multiplier)도 지원한다. 너비 승수를 감소시키면 매개변수 수(Parameter Count)와 계산 요구량(Computational Requirement)이 감소하며, 이를 증가시키면 일반적으로 표현 용량이 확장된다. 입력 이미지 해상도(Input Image Resolution)는 또 다른 조정 가능한 차원(Adjustable Dimension)을 제공하며, 개발자가 시각적 인식 요구사항(Visual Recognition Requirement)과 사용 가능한 하드웨어 자원(Hardware Resource)에 따라 모델 복잡성(Model Complexity)을 구성할 수 있도록 한다.

MobileNetV2와 MobileNetV3의 계층적 특징 추출 구조(Hierarchical Feature Extraction Structure)는 기존 이미지 분류(Image Classification)를 넘어서는 다양한 응용 분야에서의 활용을 가능하게 한다. 중간 특징 맵(Intermediate Feature Map)은 객체 탐지 헤드(Object Detection Head), 특징 피라미드 네트워크(Feature Pyramid Network, FPN), 분할 디코더(Segmentation Decoder)와 통합될 수 있다. 경량 탐지 및 분할 시스템(Lightweight Detection and Segmentation System)은 임베디드 플랫폼(Embedded Platform)과 배터리 구동 장치(Battery-Powered Device)에서 실용적인 처리 속도(Processing Speed)를 달성하기 위해 MobileNet 백본(Backbone)을 빈번하게 활용한다.

전이 학습(Transfer Learning)은 MobileNet 아키텍처의 실용적 활용성(Practical Usefulness)을 더욱 향상시킨다. 사전 학습된 모델(Pretrained Model)은 상대적으로 제한된 학습 데이터셋(Training Dataset)을 갖는 특수 응용 분야에 재사용 가능한 시각적 표현(Reusable Visual Representation)을 제공할 수 있다. 분류 헤드(Classification Head)를 교체하거나 백본 계층(Backbone Layer)을 선택적으로 미세 조정(Selective Fine-Tuning)함으로써 개발자는 MobileNetV2와 MobileNetV3를 산업 검사(Industrial Inspection), 농업 모니터링(Agricultural Monitoring), 자율 로봇 공학(Autonomous Robotics), 모바일 시각 인식 시스템(Mobile Visual Recognition System)에 적용할 수 있다.

양자화 호환성(Quantization Compatibility)은 MobileNet 설계에서 고려해야 할 또 다른 중요한 요소이다. 8비트 정수(8-Bit Integer, INT8)를 사용하는 저정밀도 추론(Reduced-Precision Inference)은 호환 가능한 하드웨어에서 모델 저장 요구량(Model Storage Requirement), 메모리 대역폭 소비량(Memory Bandwidth Consumption), 계산 비용을 감소시킬 수 있다. 범위 제한형 활성화 함수와 효율적으로 구성된 합성곱 연산은 양자화(Quantization)를 용이하게 할 수 있지만, 예측 정확도(Predictive Accuracy)를 보존하기 위해 보정(Calibration) 및 양자화 인식 학습(Quantization-Aware Training, QAT)이 필요할 수도 있다.

MobileNet 아키텍처는 우수한 이론적 효율성(Theoretical Efficiency)을 갖추고 있지만, 실제 배포 조건(Actual Deployment Condition)을 기반으로 평가해야 한다. 깊이별 합성곱은 상대적으로 낮은 산술 집약도(Arithmetic Intensity)를 나타낼 수 있으며, 계산 처리량(Computational Throughput)보다 메모리 접근(Memory Access)에 의해 성능이 제한될 수 있다. 그룹 연산(Grouped Operation), 활성화 함수, 어텐션 모듈, 연산자 융합(Operator Fusion)에 대한 하드웨어 지원(Hardware Support)은 측정된 추론 지연 시간과 전체 시스템 성능(Overall System Performance)에 상당한 영향을 미칠 수 있다.

실시간 로봇 공학(Real-Time Robotics) 및 물리적 인공지능 시스템(Physical AI System)에서 경량 MobileNet 백본은 제한된 계산 및 에너지 예산(Energy Budget) 내에서 지속적인 시각적 인지(Continuous Visual Perception)를 지원할 수 있다. 압축된 특징 추출 구조(Compact Feature Extraction Structure)는 객체 추적(Object Tracking), 위치 추정(Localization), 센서 융합(Sensor Fusion), 제어 알고리즘(Control Algorithm)과 계산 자원을 공유할 수 있도록 한다. 그러나 백본 선택(Backbone Selection)에서는 환경 변동성(Environmental Variability), 인식 신뢰성(Recognition Reliability), 전체 인지-행동 파이프라인(Perception-Action Pipeline)의 지연 시간 요구사항도 함께 고려해야 한다.

궁극적으로 MobileNetV2와 MobileNetV3는 경량 합성곱 아키텍처 설계(Lightweight Convolutional Architecture Design)가 연산 수준 효율성(Operation-Level Efficiency)에서 종합적인 하드웨어 인식 최적화(Comprehensive Hardware-Aware Optimization)로 발전하는 과정을 보여준다. MobileNetV2는 역잔차 연결(Inverted Residual Connection)과 선형 병목 구조를 근본적인 아키텍처 원칙으로 확립하였으며, MobileNetV3는 어텐션 메커니즘, 효율적인 활성화 함수, 하드웨어 기반 아키텍처 탐색(Hardware-Guided Architecture Search)을 통해 이러한 개념을 확장하였다. 두 아키텍처는 효율적이고 실제 배포 가능한 컴퓨터 비전 시스템(Deployable Computer Vision System)을 구축하기 위한 기반을 제공한다.

## 06.03 ResNeXt and WideResNet [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

ResNeXt와 WideResNet은 표현 용량(Representational Capacity)을 증가시키기 위한 대안적 접근 방식을 통해 잔차 학습(Residual Learning)의 기본 원칙을 확장한 현대 합성곱 신경망 아키텍처(Modern Convolutional Neural Network Architecture)이다. 기존 ResNet 아키텍처가 주로 네트워크 깊이(Network Depth)를 증가시켜 성능을 향상시키는 반면, ResNeXt는 추가적인 아키텍처 차원(Architectural Dimension)으로 카디널리티(Cardinality)를 도입하고, WideResNet은 네트워크 너비(Network Width)의 확장을 강조한다.

잔차 학습(Residual Learning)은 ResNeXt와 WideResNet의 공통적인 아키텍처 기반(Architectural Foundation)을 제공한다. 잔차 블록(Residual Block)은 지름길 연결(Shortcut Connection)을 통해 원래 입력에 더해지는 변환(Transformation)을 학습한다. 이러한 구성은 기울기 전파(Gradient Propagation)를 촉진하고 심층 신경망(Deep Neural Network)의 효과적인 최적화(Optimization)를 가능하게 한다. 그러나 잔차 블록의 수를 무한정 증가시키는 것이 반드시 비례적인 예측 성능(Predictive Performance)의 향상으로 이어지는 것은 아니다.

ResNeXt와 WideResNet의 개발은 깊이 중심 아키텍처 설계(Depth-Oriented Architecture Design)에서 신경망 용량(Neural Network Capacity)의 다차원 최적화(Multidimensional Optimization)로 전환되는 광범위한 흐름을 반영한다. 네트워크 깊이는 순차적 변환(Sequential Transformation)의 수를 결정하고, 네트워크 너비는 특징 채널(Feature Channel)의 수를 제어하며, 카디널리티는 병렬 변환(Parallel Transformation)의 수를 나타낸다. 이러한 차원은 시각적 표현 학습(Visual Representation Learning)을 향상시키기 위한 상호 보완적인 메커니즘을 제공한다.

ResNeXt는 2017년 Saining Xie와 공동 연구자들에 의해 집계된 잔차 변환(Aggregated Residual Transformation)이라는 개념을 통해 소개되었다. 주요 목적은 지나치게 복잡한 아키텍처 구성(Architectural Configuration)을 도입하지 않으면서 잔차 신경망(Residual Network)의 표현 용량을 향상시키는 것이다. ResNeXt는 서로 다른 구조를 갖는 이질적인 계산 분기(Heterogeneous Computational Branch)를 구축하는 대신, 동일한 구조적 위상(Structural Topology)을 공유하는 여러 변환을 집계한다.

ResNeXt의 기본 구성 요소(Fundamental Building Block)는 출력이 합산(Summation)을 통해 집계되는 여러 병렬 변환으로 구성된다. 각각의 변환은 유사한 합성곱 연산(Convolutional Operation)의 순서를 사용하여 입력 표현(Input Representation)을 처리한다. 이후 집계된 표현(Aggregated Representation)은 잔차 연결(Residual Connection)을 통해 원래 입력과 결합되며, 이를 통해 기존 잔차 학습과 관련된 최적화상의 이점(Optimization Advantage)을 유지한다.

카디널리티(Cardinality)는 ResNeXt를 정의하는 핵심 아키텍처 특성(Architectural Characteristic)이다. 이는 잔차 블록 내부에 존재하는 병렬 변환 경로(Parallel Transformation Path)의 수를 나타낸다. 개별 변환의 차원(Dimensionality)이 적절하게 조정되는 경우, 카디널리티를 증가시키면 네트워크 깊이나 전체 계산 복잡성(Computational Complexity)을 크게 증가시키지 않고도 더욱 다양한 특징 변환(Feature Transformation)을 학습할 수 있다.

집계된 변환(Aggregated Transformation)은 명시적으로 분리된 계산 분기(Computational Branch)를 사용하여 구현할 수 있지만, ResNeXt는 일반적으로 동등하면서도 더욱 간결한 구현을 달성하기 위해 그룹 합성곱(Grouped Convolution)을 활용한다. 그룹 합성곱은 입력 채널(Input Channel)과 출력 채널(Output Channel)을 독립적인 그룹으로 분할하여 각 그룹이 공간 필터링(Spatial Filtering)을 개별적으로 수행하도록 한다. 이러한 구성은 그룹 합성곱 연산 내부의 밀집 채널 상호작용(Dense Channel Interaction)을 감소시킨다.

일반적인 ResNeXt 병목 블록(Bottleneck Block)은 초기 점별 합성곱(Pointwise Convolution), 그룹 공간 합성곱(Grouped Spatial Convolution), 최종 점별 합성곱으로 구성된다. 초기 합성곱은 입력을 중간 표현(Intermediate Representation)으로 변환하며, 그룹 합성곱은 여러 채널 그룹(Channel Group)을 통해 공간적 특징(Spatial Feature)을 추출한다. 최종 합성곱은 이러한 그룹 사이의 정보를 통합하고 필요한 출력 차원(Output Dimensionality)을 생성한다.

ResNeXt 아키텍처는 일반적으로 카디널리티와 각 그룹에 해당하는 병목 너비(Bottleneck Width)를 명시하는 표기법(Notation)을 사용하여 구분된다. 예를 들어 ResNeXt-50 32×4d는 50개의 계층, 32개의 변환 그룹(Transformation Group), 그룹당 4개 채널의 기준 병목 너비(Base Bottleneck Width)를 갖는 잔차 신경망을 나타낸다. 이러한 표기법은 서로 다른 구성을 구분하는 동시에 내부 계산 구조(Internal Computational Organization)에 대한 해석 가능한 설명을 제공한다.

ResNeXt와 관련된 실험 결과(Experimental Result)는 유사한 계산 예산(Computational Budget)에서 카디널리티를 증가시키는 것이 깊이나 너비를 증가시키는 것보다 이미지 분류 정확도(Image Classification Accuracy)를 더욱 효과적으로 향상시킬 수 있음을 보여주었다. 이러한 연구 결과는 카디널리티를 합성곱 아키텍처 설계(Convolutional Architecture Design)의 중요한 차원으로 확립하였다. 그러나 그 효과는 선택된 그룹 너비(Group Width), 네트워크 구성(Network Configuration), 학습 방법론(Training Methodology), 대상 데이터셋(Target Dataset)의 특성에 따라 달라진다.

넓은 잔차 신경망(Wide Residual Network)으로도 알려진 WideResNet은 2016년 Sergey Zagoruyko와 Nikos Komodakis에 의해 소개되었다. WideResNet의 개발은 우수한 예측 성능을 달성하기 위해 잔차 신경망이 지속적으로 깊어져야 한다는 가정에 도전한다. 대신 WideResNet은 채널 너비(Channel Width)를 크게 증가시킨 상대적으로 얕은 잔차 아키텍처(Shallower Residual Architecture)가 경쟁력 있거나 더욱 향상된 표현 능력(Representational Capability)을 제공할 수 있는지를 탐구한다.

WideResNet의 근본적인 개발 동기(Fundamental Motivation)는 극도로 깊은 잔차 신경망에서 나타나는 특징 재사용(Feature Reuse)의 감소와 관련된다. 네트워크가 다수의 순차적 잔차 블록(Sequential Residual Block)을 포함하는 경우, 일부 변환은 최종 표현(Final Representation)에 상대적으로 적게 기여할 수 있다. 네트워크 너비를 증가시키면 개별 블록이 더욱 풍부한 시각적 특징(Visual Feature)의 집합을 학습할 수 있으며, 이를 통해 과도한 순차적 처리(Sequential Processing)의 필요성을 감소시킬 수 있다.

WideResNet은 잔차 블록 내부의 채널 수를 제어하는 너비 확장 계수(Widening Factor)를 도입한다. 너비 확장 계수가 1인 경우 기준 채널 구성(Baseline Channel Configuration)에 해당하며, 더 큰 값은 채널 차원(Channel Dimensionality)을 비례적으로 증가시킨다. 이러한 접근 방식은 잔차 신경망의 계층적 구성(Hierarchical Organization)을 근본적으로 변경하지 않으면서 아키텍처 용량(Architectural Capacity)을 조정할 수 있는 간단하고 명확한 메커니즘을 제공한다.

WideResNet 모델은 일반적으로 WRN-28-10과 같은 표기법으로 표현되며, 첫 번째 숫자는 네트워크 깊이를 나타내고 두 번째 숫자는 너비 확장 계수를 나타낸다. 따라서 WRN-28-10 아키텍처는 28개의 계층을 포함하며 기준 구성(Baseline Configuration)에 대해 10의 너비 확장 계수를 사용한다. 이러한 표기법은 네트워크 깊이와 채널 너비의 다양한 조합을 체계적으로 비교(Systematic Comparison)할 수 있도록 한다.

초기 WideResNet 아키텍처에서 사용되는 잔차 블록은 일반적으로 정규화(Normalization) 및 활성화 연산(Activation Operation)을 포함하는 두 개의 공간 합성곱 계층(Spatial Convolutional Layer)으로 구성된다. 극도로 깊은 잔차 신경망과 비교하여 넓은 블록(Wider Block)은 개별 변환 단계(Transformation Stage)에 더욱 많은 계산 용량(Computational Capacity)을 배분한다. 지름길 연결은 잔차 학습 구성을 유지하는 동시에 필요한 경우 투영 연산(Projection Operation)을 통해 채널 차원의 변화를 수용한다.

WideResNet은 잔차 블록 내부의 규제 메커니즘(Regularization Mechanism)으로 드롭아웃(Dropout)을 활용하는 방법도 탐구한다. 채널 너비를 증가시키면 학습 가능한 매개변수(Trainable Parameter)의 수가 크게 증가하며, 특히 학습 데이터셋(Training Dataset)이 제한적인 경우 과적합(Overfitting)에 대한 취약성이 증가할 수 있다. 합성곱 변환 사이에 드롭아웃을 적용하면 학습 과정에서 특정 특징 응답(Feature Response)에 대한 과도한 의존성을 억제함으로써 일반화 성능(Generalization Performance)을 향상시킬 수 있다.

WideResNet의 계산 특성(Computational Characteristic)은 깊이 중심 잔차 아키텍처(Depth-Oriented Residual Architecture)의 계산 특성과 다르다. 더욱 넓은 합성곱 계층은 많은 특징 채널을 동시에 처리하므로 현대 GPU에서 향상된 병렬 처리(Parallel Processing) 기회를 제공할 수 있다. 그러나 네트워크 너비의 증가는 매개변수 수(Parameter Count), 산술적 복잡성(Arithmetic Complexity), 활성화 메모리 요구량(Activation Memory Requirement)을 증가시키며, 특히 기존의 밀집 합성곱 연산(Dense Convolutional Operation)을 사용하는 경우 이러한 증가가 더욱 두드러진다.

따라서 ResNeXt와 WideResNet은 잔차 아키텍처 내부에서 계산 자원(Computational Resource)을 배분하기 위한 서로 다른 전략을 대표한다. ResNeXt는 여러 그룹화된 변환(Grouped Transformation)을 강조하고 카디널리티를 증가시키는 반면, WideResNet은 개별 변환의 채널 용량(Channel Capacity)을 확장한다. 두 접근 방식은 모두 네트워크 깊이 이외의 아키텍처 차원을 통해서도 표현 성능(Representational Performance)을 향상시킬 수 있음을 보여준다.

이러한 아키텍처를 비교할 때 카디널리티와 네트워크 너비 사이의 관계는 특히 중요하다. 그룹당 고정된 너비(Fixed Width per Group)를 유지하면서 카디널리티를 증가시키면 전체 중간 채널 차원(Total Intermediate Channel Dimensionality)도 증가한다. 따라서 실제 구현(Practical Implementation)에서 카디널리티와 너비는 완전히 독립적인 요소가 아니다. 의미 있는 비교(Meaningful Comparison)를 수행하기 위해서는 매개변수 수, 산술 연산량(Arithmetic Operation Count), 기타 관련 계산 제약 조건(Computational Constraint)을 통제해야 한다.

ResNeXt와 WideResNet은 모두 이미지 분류(Image Classification)를 넘어서는 다양한 응용 분야를 위한 범용 시각 백본(General-Purpose Visual Backbone)으로 기능할 수 있다. 계층적 특징 추출 단계(Hierarchical Feature Extraction Stage)는 여러 공간 해상도(Spatial Resolution)에서 중간 표현을 생성하며, 이를 통해 객체 탐지 네트워크(Object Detection Network), 특징 피라미드 아키텍처(Feature Pyramid Architecture), 분할 디코더(Segmentation Decoder)와의 통합을 가능하게 한다. 사전 학습된 백본 가중치(Pretrained Backbone Weight)는 전이 학습(Transfer Learning)을 통해 특수한 컴퓨터 비전 작업(Specialized Computer Vision Task)에 대한 적응을 추가적으로 지원한다.

산업용 컴퓨터 비전 응용 분야(Industrial Computer Vision Application)에서 더욱 넓은 잔차 표현(Wider Residual Representation)은 미세한 질감 변화(Subtle Texture Variation), 표면 결함(Surface Defect), 복잡한 시각적 패턴(Complex Visual Pattern)을 구분하기 위한 충분한 표현 용량을 제공할 수 있다. ResNeXt 역시 그룹화된 변환을 통해 다양한 특징 추출(Feature Extraction)을 지원할 수 있다. 그러나 어느 아키텍처 전략도 모든 응용 분야에서 우수한 성능을 보장하지는 않으므로 데이터셋별 평가(Dataset-Specific Evaluation)와 통제된 비교 실험(Controlled Comparative Experiment)이 필수적이다.

실질적인 아키텍처 선택(Practical Architecture Selection)은 하드웨어 실행 특성(Hardware Execution Characteristic)도 고려해야 한다. ResNeXt의 그룹 합성곱은 이론적인 산술적 복잡성을 감소시킬 수 있지만, 그룹 연산(Grouped Operation)에 대한 지원이 제한적인 하드웨어에서는 실행 비효율성(Execution Inefficiency)을 초래할 수 있다. WideResNet은 밀집 합성곱을 통해 우수한 GPU 활용률(GPU Utilization)을 달성할 수 있지만, 더욱 큰 특징 맵(Feature Map)과 매개변수 수는 메모리 소비량(Memory Consumption) 및 에너지 요구량(Energy Requirement)을 증가시킬 수 있다.

로봇 공학(Robotics)과 물리적 인공지능 시스템(Physical AI System)에서 ResNeXt와 WideResNet 사이의 선택은 단순한 분류 정확도(Classification Accuracy)가 아니라 전체 인지 파이프라인(Complete Perception Pipeline)을 고려해야 한다. 시각적 특징 추출(Visual Feature Extraction)은 객체 추적(Object Tracking), 위치 추정(Localization), 센서 융합(Sensor Fusion), 의사결정 과정(Decision-Making Process)과 함께 수행되어야 한다. 따라서 추론 지연 시간(Inference Latency), 지속적인 처리량(Sustained Processing Throughput), 가용 메모리(Memory Availability), 전력 소비량(Power Consumption)은 중요한 아키텍처 평가 기준(Architectural Evaluation Criterion)이 된다.

궁극적으로 ResNeXt와 WideResNet은 현대 잔차 백본 설계(Modern Residual Backbone Design)가 네트워크 깊이, 너비, 카디널리티, 계산 효율성(Computational Efficiency) 사이의 균형을 달성하는 과정임을 보여준다. ResNeXt는 특징 다양성(Feature Diversity)을 증가시키기 위한 체계적인 메커니즘으로 집계된 변환을 확립하였으며, WideResNet은 개별 잔차 블록에 더욱 많은 표현 용량을 배분하는 방식의 장점을 강조한다. 두 아키텍처는 확장 가능하고 하드웨어를 고려한 합성곱 신경망(Scalable and Hardware-Aware Convolutional Neural Network)을 이해하기 위한 중요한 기반을 제공한다.

## 06.04 RegNet [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

RegNet은 네트워크 설계(Network Design)에 체계적이고 확장 가능한 접근 방식을 제공하기 위해 개발된 합성곱 신경망 아키텍처 계열(Convolutional Neural Network Architecture Family)이다. 2020년 Facebook AI Research의 연구자들에 의해 소개된 RegNet은 수동으로 구성된 아키텍처나 제약 없는 신경망 아키텍처 탐색(Neural Architecture Search)에만 의존하는 대신, 규칙적이고 해석 가능한 네트워크 설계 공간(Network Design Space)을 식별하는 데 중점을 둔다. 핵심 목표는 예측 정확도(Predictive Accuracy)에서 경쟁력을 유지하면서 예측 가능한 계산 특성(Predictable Computational Characteristics)을 갖는 효율적인 네트워크를 구축하는 것이다.

전통적인 CNN 아키텍처 개발(Architecture Development)은 일반적으로 네트워크 단계(Network Stage)의 수, 각 단계의 깊이, 채널 차원(Channel Dimensionality), 합성곱 커널 크기(Convolutional Kernel Size), 기타 구조적 매개변수(Structural Parameter)를 수동 실험을 통해 선택하는 과정을 포함한다. 이러한 접근 방식은 ResNet과 EfficientNet 같은 성공적인 아키텍처를 만들어냈지만, 분석과 체계적인 확장이 어려운 복잡한 구성을 초래할 수 있다. RegNet은 구조화된 아키텍처 설계 공간(Structured Architectural Design Space)을 탐구함으로써 이러한 문제에 접근한다.

RegNet의 근본적인 원칙은 단계별 너비(Stage Width)와 블록 구성(Block Configuration)을 결정하는 단순하고 규칙적인 패턴을 통해 효과적인 네트워크 아키텍처를 구축할 수 있다는 것이다. RegNet은 모든 네트워크 단계의 채널 차원을 독립적으로 선택하는 대신, 예측 가능한 증가 패턴에 따라 채널 너비(Channel Width)를 생성하는 매개변수화된 함수(Parameterization Function)를 사용한다. 이러한 접근 방식은 아키텍처 복잡성을 감소시키고 일관된 계산 제약 조건(Computational Constraint) 아래에서 서로 다른 네트워크 구성을 더욱 쉽게 비교할 수 있도록 한다.

RegNet은 공통적인 구조적 규칙(Structural Rule)에 의해 정의되는 다양한 네트워크 아키텍처의 집합인 설계 공간(Design Space) 개념을 도입한다. 제약 없이 하나의 최적 아키텍처를 탐색하는 대신, 연구자들은 신중하게 선택된 설계 매개변수(Design Parameter)를 통해 생성되는 네트워크 계열을 탐색한다. 이러한 방법론은 아키텍처 탐색을 더욱 해석 가능하게 만들고 어떤 구조적 패턴이 일관되게 우수한 성능을 제공하는지 이해할 수 있도록 한다.

RegNet 설계 방법론의 주요 구성 요소는 네트워크 너비 함수(Network Width Function)의 활용이다. 너비 함수는 네트워크의 순차적인 블록을 따라 채널 수가 어떻게 변화하는지를 결정한다. RegNet은 개념적인 연속 표현(Continuous Representation)에서 선형 매개변수화(Linear Parameterization)를 사용하며, 각 블록의 너비는 사전에 정의된 매개변수에 의해 결정되는 기울기(Slope)에 따라 증가한다. 이후 생성된 너비는 유효한 채널 차원(Channel Dimension)에 맞도록 양자화(Quantization)된다.

선형 너비 함수(Linear Width Function)는 초기 너비(Initial Width), 기울기(Slope), 양자화 매개변수(Quantization Parameter)를 사용하여 표현할 수 있다. 초기 너비는 시작 채널 용량(Starting Channel Capacity)을 결정하며, 기울기는 네트워크 깊이에 따라 채널 차원이 얼마나 빠르게 증가하는지를 제어한다. 양자화는 생성된 너비를 이산적인 채널 구성(Discrete Channel Configuration)으로 그룹화하여 모든 블록에 고유한 채널 수를 부여하는 대신 동일한 너비를 갖는 블록의 연속적인 구간을 생성한다.

이러한 매개변수화(Parameterization)는 각 계층의 채널 차원을 독립적으로 선택하는 불규칙한 아키텍처보다 구현과 최적화가 쉬운 규칙적인 네트워크 구조(Regular Network Structure)를 생성한다. 반복되는 채널 너비(Repeated Width)는 일관된 계산 특성을 갖는 블록 그룹을 형성하며, 그룹 사이의 전환은 표현 용량(Representational Capacity)의 통제된 증가를 유도한다. 이러한 규칙성은 아키텍처 스케일링 결정(Architectural Scaling Decision)의 해석 가능성도 향상시킨다.

RegNet 네트워크는 일반적으로 여러 단계로 구성되며, 각 단계는 특정 공간 해상도(Spatial Resolution)에서 작동하는 일련의 계산 블록(Computational Block)을 포함한다. 다운샘플링(Downsampling)은 선택된 단계 전환(Stage Transition)에서 수행되며, 특징 맵 차원(Feature Map Dimension)을 감소시키는 동시에 채널 용량을 증가시킨다. 이러한 계층적 구조(Hierarchical Structure)를 통해 초기 단계는 상세한 공간 정보를 보존하고 깊은 단계는 점차 추상화된 의미적 표현(Abstract Semantic Representation)을 형성한다.

RegNet에서 사용되는 계산 블록(Computational Block)은 일반적으로 병목 잔차 구조(Bottleneck Residual Structure)를 기반으로 한다. 이러한 블록은 점별 합성곱(Pointwise Convolution)을 통해 입력 채널 차원을 감소시키고, 더 큰 합성곱 커널을 사용하는 공간 합성곱(Spatial Convolution)을 통해 특징을 추출한 다음, 표현을 필요한 출력 차원(Output Dimensionality)으로 확장한다. 잔차 연결(Residual Connection)은 변환된 특징을 원래 입력과 결합하여 깊은 네트워크 구성에서도 안정적인 최적화(Stable Optimization)를 지원한다.

RegNet은 병목 구조 내부에 그룹 합성곱(Grouped Convolution)을 일반적으로 활용한다. 그룹 합성곱은 채널을 별도의 처리 그룹으로 분할하여 유용한 표현 다양성(Representational Diversity)을 유지하면서 공간 변환(Spatial Transformation)에 필요한 계산량을 감소시킨다. 그룹 수(Number of Groups)와 병목 너비(Bottleneck Width)는 계산 효율성과 특징 상호작용(Feature Interaction) 사이의 관계에 영향을 미치므로 전체 아키텍처에서 중요한 매개변수가 된다.

그룹 너비(Group Width)는 각 합성곱 그룹에 할당되는 채널 수를 결정하므로 특히 중요하다. 그룹 너비를 고정한 상태에서 중간 채널 수(Intermediate Channel Count)가 증가하면 그룹 수도 그에 따라 증가한다. 이러한 관계를 통해 RegNet 구성은 개별 블록마다 임의적인 변경을 수행하지 않고도 중간 특징 변환(Intermediate Feature Transformation)의 구조를 제어할 수 있다.

RegNet은 잔차 학습(Residual Learning) 및 현대 CNN 최적화(Modern CNN Optimization)와 관련된 설계 원칙도 통합한다. 배치 정규화(Batch Normalization)와 비선형 활성화 함수(Nonlinear Activation Function)는 학습을 안정화하고 효과적인 특징 변환을 지원하는 데 사용된다. 구체적인 구현 방식에 따라 입력 및 출력 텐서 차원(Input and Output Tensor Dimension)의 호환성을 유지하도록 잔차 연결과 다운샘플링 연산(Downsampling Operation)이 구성된다.

RegNet 계열은 서로 다른 계산 예산(Computational Budget)을 위해 설계된 여러 모델 구성(Model Configuration)을 포함한다. 대표적인 변형으로는 서로 연관된 두 가지 아키텍처 계열인 RegNetX와 RegNetY가 있다. RegNetX는 규칙적인 그룹 합성곱 잔차 블록(Regular Grouped Convolutional Residual Block)을 강조하며, RegNetY는 채널 수준 특징 재조정(Channel-Level Feature Recalibration)과 표현 선택성(Representational Selectivity)을 향상시키기 위해 압축 및 활성화 모듈(Squeeze-and-Excitation Module)을 통합한다.

RegNetX는 구조화된 네트워크 설계(Structured Network Design)와 계산 효율성 사이의 관계를 연구하기 위한 비교적 간단한 아키텍처를 제공한다. 그룹 합성곱 병목 블록(Grouped Convolution Bottleneck Block)은 규칙적인 채널 구성을 통해 효율적인 특징 추출을 가능하게 한다. 이 아키텍처는 지나치게 복잡한 계산 연산을 요구하지 않으면서도 신중하게 설계된 구조적 패턴을 통해 경쟁력 있는 성능을 달성할 수 있음을 보여준다.

RegNetY는 선택된 잔차 블록에 압축 및 활성화 모듈을 통합함으로써 이러한 접근 방식을 확장한다. 이 모듈은 전역 평균 풀링(Global Average Pooling)을 사용하여 공간 정보를 요약하고 채널별 가중 계수(Channel-Specific Weighting Coefficient)를 생성한다. 결과적으로 수행되는 재조정(Recalibration)은 정보량이 높은 특징 채널(Informative Feature Channel)을 강조하고 관련성이 낮은 응답을 억제하여 입력 이미지에 대한 네트워크의 표현 적응 능력을 향상시킨다.

RegNetX와 RegNetY의 차이는 중요한 아키텍처 절충점(Architectural Trade-Off)을 보여준다. RegNetX는 비교적 단순한 특징 변환(Feature Transformation)을 사용하는 구조화된 합성곱 계산(Structured Convolutional Computation)에 중점을 두는 반면, RegNetY는 특징 선택(Feature Selection)을 개선하기 위해 추가적인 어텐션 기반 처리(Attention-Based Processing)를 도입한다. 후자는 더욱 강력한 표현 성능을 제공할 수 있지만, 추가 연산이 추론 지연 시간(Inference Latency)과 메모리 요구량(Memory Requirement)에 영향을 미칠 수 있다.

RegNet 아키텍처 계열은 일반적으로 대략적인 계산 복잡성과 구성을 나타내는 모델 이름(Model Name)을 통해 구분된다. 대표적인 예로 RegNetX-400MF, RegNetX-800MF, RegNetY-400MF 및 더 큰 모델 변형이 있다. MF 표기는 해당 평가 구성(Evaluation Configuration)에서 수백만 단위로 측정되는 대략적인 부동소수점 연산량(Floating-Point Operations)을 나타낸다. 이러한 모델 계열을 통해 개발자는 사용 가능한 계산 자원에 적합한 아키텍처를 선택할 수 있다.

RegNet의 가장 중요한 기여 중 하나는 아키텍처 규칙성(Architecture Regularity)과 하드웨어 효율성(Hardware Efficiency) 사이의 관계를 강조한다는 점이다. 불규칙한 채널 차원과 일관성이 부족한 블록 구조는 구현 복잡성(Implementation Complexity)을 증가시키고 하드웨어 활용률(Hardware Utilization)을 감소시킬 수 있다. RegNet의 규칙적인 구성은 현대 가속기(Modern Accelerator)에서 메모리 접근(Memory Access), 합성곱 실행(Convolution Execution), 병렬 처리(Parallel Processing)를 더욱 쉽게 최적화할 수 있도록 한다.

그러나 규칙적인 아키텍처 구조가 자동으로 가장 낮은 추론 지연 시간을 보장하는 것은 아니다. 실제 실행 성능(Actual Execution Performance)은 프로세서 아키텍처(Processor Architecture), 메모리 대역폭(Memory Bandwidth), 지원되는 합성곱 알고리즘(Convolution Algorithm), 텐서 레이아웃(Tensor Layout), 소프트웨어 구현(Software Implementation)에 따라 달라진다. 그룹 합성곱은 일부 GPU에서는 효율적일 수 있지만 그룹 연산에 대한 지원이 제한적인 하드웨어에서는 상대적으로 불리할 수 있다. 따라서 실제 벤치마킹(Practical Benchmarking)은 여전히 필수적이다.

RegNet은 계층적 특징 추출 단계(Hierarchical Feature Extraction Stage)가 재사용 가능한 시각적 표현(Reusable Visual Representation)을 제공하기 때문에 전이 학습(Transfer Learning)에도 적합하다. ImageNet과 같은 대규모 데이터셋에서 사전 학습된 모델(Pretrained Model)은 특수한 분류, 탐지, 분할 작업에 맞게 조정할 수 있다. 분류 헤드(Classification Head)를 교체하고 백본 단계(Backbone Stage)를 선택적으로 미세 조정함으로써 개발자는 학습된 시각적 특징을 재사용하면서 작업별로 필요한 학습 데이터의 양을 감소시킬 수 있다.

객체 탐지(Object Detection) 응용 분야에서 RegNet은 여러 공간 해상도의 특징 맵을 생성하는 백본으로 활용될 수 있다. 이러한 표현은 특징 피라미드 네트워크(Feature Pyramid Network) 및 탐지 헤드(Detection Head)와 통합되어 객체 위치 추정(Object Localization)과 분류를 지원한다. 규칙적인 단계 구성은 명확하게 정의된 해상도에서 중간 특징을 추출할 수 있도록 하며, 이는 다중 스케일 탐지 시스템(Multi-Scale Detection System)을 구축할 때 특히 유용하다.

의미론적 분할(Semantic Segmentation)과 인스턴스 분할(Instance Segmentation)에서 RegNet은 국소적인 시각 정보(Local Visual Information)와 깊은 의미적 표현(Deep Semantic Representation)을 결합하는 계층적 특징을 제공한다. 분할 디코더(Segmentation Decoder)는 백본의 초기 단계에서 추출한 특징을 통합하면서 공간 해상도를 점진적으로 복원할 수 있다. 이러한 접근 방식은 세부적인 경계 인식(Boundary Recognition)과 높은 수준의 객체 이해(Object Understanding)를 모두 지원한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 RegNet은 표면 검사(Surface Inspection), 제품 분류(Product Classification), 결함 인식(Defect Recognition), 시각적 품질 평가(Visual Quality Assessment)에 적용할 수 있다. 구조화된 아키텍처를 통해 개발자는 통제된 계산 예산 아래에서 서로 다른 모델 크기를 평가할 수 있다. RegNetX와 RegNetY 사이의 선택은 시각적 패턴의 복잡성, 사용 가능한 학습 데이터, 허용 가능한 추론 지연 시간, 요구되는 인식 정확도에 따라 달라진다.

로봇 공학(Robotics)과 물리적 인공지능(Physical AI) 응용 분야에서 RegNet은 제한된 계산 환경에서 작동하는 인지 시스템(Perception System)을 위한 시각적 특징 추출을 제공할 수 있다. 중간 특징 맵은 객체 탐지, 장애물 인식(Obstacle Recognition), 장면 분류(Scene Classification) 및 기타 인지 작업을 지원할 수 있다. 그러나 배포 결정(Deployment Decision)에서는 이미지 획득(Image Acquisition), 전처리(Preprocessing), 추론(Inference), 후처리(Postprocessing), 추적(Tracking), 제어 시스템(Control System)과의 통신을 포함하는 전체 처리 파이프라인(Complete Processing Pipeline)을 고려해야 한다.

모델 평가는 분류 정확도나 이론적인 부동소수점 연산량만을 고려해서는 안 된다. 매개변수 수(Parameter Count)는 모델 저장 요구량(Model Storage Requirement)을 결정하며, 활성화 메모리(Activation Memory)는 실행 중 메모리 소비량(Runtime Memory Consumption)에 영향을 미친다. 추론 지연 시간, 처리량(Throughput), 에너지 소비량(Energy Consumption), 지속적인 열 성능(Sustained Thermal Performance)은 실제 운영 적합성(Operational Suitability)에 관한 추가적인 정보를 제공한다. 이러한 측정값은 임베디드 GPU와 엣지 컴퓨팅 장치(Edge Computing Device)에 RegNet을 배포할 때 특히 중요하다.

RegNet은 신경망 아키텍처 설계 공간(Neural Network Architecture Design Space)을 연구하기 위한 유용한 기반도 제공한다. 매개변수화된 너비 생성(Parameterization-Based Width Generation)은 네트워크 구조의 수학적 규칙화(Mathematical Regularization)를 통해 아키텍처 복잡성을 감소시킬 수 있음을 보여준다. 개발자는 모든 계층을 독립적인 설계 결정으로 취급하는 대신 전체 네트워크 구성을 제어하는 의미 있는 소수의 매개변수를 탐색할 수 있다.

RegNet과 다른 현대 백본(Modern Backbone)의 관계는 아키텍처 최적화를 위한 서로 다른 접근 방식을 보여준다. EfficientNet은 깊이, 너비, 이미지 해상도 전반에 걸친 복합 스케일링(Compound Scaling)을 강조한다. ResNeXt는 집계된 변환(Aggregated Transformation)을 통해 카디널리티(Cardinality)를 도입하며, WideResNet은 잔차 블록 내부의 채널 너비를 증가시킨다. RegNet은 규칙적인 네트워크 설계 공간과 해석 가능한 너비 분포(Interpretable Width Distribution)에 중점을 두며, 확장 가능한 CNN 개발을 위한 상호 보완적인 접근 방식을 제공한다.

궁극적으로 RegNet은 효과적인 CNN 아키텍처 설계가 반드시 더욱 복잡한 구조나 제한 없는 아키텍처 탐색을 요구하지는 않는다는 점을 보여준다. 네트워크 너비, 단계 구성, 계산 블록에서 규칙적인 패턴을 식별함으로써 RegNet은 확장 가능하고 효율적인 시각 백본(Scalable and Efficient Visual Backbone)을 구축하기 위한 체계적인 방법론을 제공한다. RegNetX와 RegNetY 계열은 구조화된 합성곱 설계(Structured Convolutional Design)가 다양한 컴퓨터 비전 응용 분야에서 표현 용량, 계산 비용, 실제 하드웨어 배포(Practical Hardware Deployment) 사이의 균형을 어떻게 달성할 수 있는지를 보여준다.

## 06.05 ConvNeXt [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

ConvNeXt는 체계적인 아키텍처 현대화(Architectural Modernization)를 통해 기존 합성곱 신경망(CNN)이 비전 트랜스포머(Vision Transformer)와 여전히 높은 경쟁력을 유지할 수 있음을 보여주는 현대적인 합성곱 신경망 아키텍처(Modern Convolutional Neural Network Architecture)이다. 2022년 Meta AI 연구자들에 의해 소개된 ConvNeXt는 ResNet의 설계 원칙을 재검토하고 트랜스포머 기반 시각 모델(Transformer-Based Vision Model)에서 두드러지게 사용된 여러 아키텍처 기법을 통합한다. 핵심 목표는 합성곱 신경망의 근본적인 계산적 장점과 계층적 특징 추출 능력(Hierarchical Feature Extraction Capability)을 유지하면서 아키텍처를 현대화하는 것이다.

ConvNeXt의 개발은 특히 비전 트랜스포머(Vision Transformer, ViT)와 스윈 트랜스포머(Swin Transformer) 아키텍처의 성능 향상에 의해 동기를 얻었다. 이러한 모델은 대규모 사전 학습(Large-Scale Pretraining)과 신중하게 설계된 학습 전략(Training Strategy)을 통해 어텐션 기반 네트워크(Attention-Based Network)가 우수한 시각적 인식 성능(Visual Recognition Performance)을 달성할 수 있음을 보여주었다. ConvNeXt는 합성곱 연산(Convolutional Operation)을 포기하는 대신, 트랜스포머에서 영감을 얻은 일부 설계 원칙을 도입하여 기존 CNN 아키텍처가 이에 필적하는 성능을 달성할 수 있는지를 탐구한다.

ConvNeXt는 ResNet 스타일의 계층적 아키텍처(Hierarchical Architecture)를 기반으로 하지만 내부 계산 블록(Computational Block)을 상당 부분 재설계하였다. 기존 ResNet 아키텍처는 일반적인 합성곱 연산, 상대적으로 작은 커널, 배치 정규화(Batch Normalization)에 크게 의존한다. ConvNeXt는 더 큰 깊이별 합성곱 커널(Larger Depthwise Convolution Kernel), 수정된 채널 확장 전략(Channel Expansion Strategy), 계층 정규화(Layer Normalization), 현대적인 활성화 함수(Modern Activation Function)를 도입하여 이러한 구성 요소를 개선한다.

ConvNeXt의 가장 중요한 아키텍처 변경 사항 중 하나는 대형 커널 깊이별 합성곱(Large-Kernel Depthwise Convolution)의 사용이다. 기존 CNN은 국소적인 공간 패턴(Local Spatial Pattern)을 추출하기 위해 3×3과 같은 작은 커널을 자주 사용한다. ConvNeXt는 주요 계산 블록 내부에 7×7 깊이별 합성곱을 사용하여 공간적 상호작용 범위(Spatial Interaction Range)를 확장한다. 이를 통해 모든 채널에 걸쳐 비용이 높은 밀집 합성곱(Dense Convolution)을 수행하지 않고도 개별 채널이 더 넓은 공간 영역에서 정보를 통합할 수 있다.

깊이별 합성곱(Depthwise Convolution)은 자체 공간 필터(Spatial Filter)를 사용하여 각 입력 채널을 독립적으로 처리한다. 공간 필터링과 채널 혼합(Channel Mixing)을 하나의 연산으로 수행하는 표준 합성곱(Standard Convolution)과 달리, 깊이별 합성곱은 이러한 계산 과정을 분리한다. ConvNeXt는 이러한 특성을 활용하여 상대적으로 효율적인 계산 특성(Computational Characteristic)을 유지하면서 공간 수용 영역(Spatial Receptive Field)을 확장한다.

더 큰 합성곱 커널의 사용은 CNN과 비전 트랜스포머 사이의 중요한 연관성을 반영한다. 셀프 어텐션 메커니즘(Self-Attention Mechanism)은 트랜스포머 아키텍처가 이미지 토큰(Image Token) 사이의 관계를 더 넓은 공간 영역에 걸쳐 모델링할 수 있도록 한다. 대형 커널 깊이별 합성곱은 CNN이 공간적 문맥(Spatial Context)을 확장하기 위한 대안적인 메커니즘을 제공한다. 이러한 연산은 수학적으로 서로 다르지만, 모두 이미지의 더 넓은 영역에 걸쳐 정보를 통합하는 데 기여한다.

깊이별 합성곱 이후 ConvNeXt는 계층 정규화와 점별 변환(Pointwise Transformation)을 통한 채널 확장(Channel Expansion)을 적용한다. 채널 확장 계층(Channel Expansion Layer)은 일반적으로 특징 차원(Feature Dimensionality)을 4배 증가시킨다. 이렇게 확장된 표현은 비선형 특징 변환(Nonlinear Feature Transformation)을 위한 추가적인 용량을 제공하여 네트워크가 시각 정보의 더욱 표현력 있는 조합을 학습할 수 있도록 한다.

확장된 특징 표현(Expanded Feature Representation)은 GELU 활성화 함수(GELU Activation Function)를 사용하여 처리된다. GELU는 초기 CNN 아키텍처에서 일반적으로 사용되었던 기존 ReLU 활성화 함수와 다른 부드러운 비선형 변환(Smooth Nonlinear Transformation)을 제공한다. GELU의 도입은 트랜스포머 기반 모델 설계의 영향을 반영하며, GELU는 트랜스포머 아키텍처에서 널리 사용되는 활성화 함수가 되었다. 이후 변환된 표현은 다시 원래의 채널 차원(Channel Dimensionality)으로 투영된다.

ConvNeXt는 변환된 표현을 원래 입력에 더하는 잔차 연결(Residual Connection)을 사용한다. 이를 통해 내부 계산 구조가 기존 잔차 병목 블록(Residual Bottleneck Block)과 상당히 달라지더라도 잔차 학습(Residual Learning)의 최적화상 장점을 유지할 수 있다. 또한 변환 분기(Transformed Branch)에 학습 가능한 계층 스케일 매개변수(Learnable Layer Scale Parameter)를 적용할 수 있으며, 이를 통해 잔차 업데이트(Residual Update)의 초기 크기를 제어하여 최적화 안정성을 향상시킨다.

정규화 전략(Normalization Strategy)은 ConvNeXt의 또 다른 중요한 구성 요소이다. 기존 ResNet 아키텍처는 일반적으로 미니배치(Mini-Batch)의 샘플 및 공간 차원에 걸쳐 통계 정보를 계산하는 배치 정규화를 사용한다. ConvNeXt는 대신 개별 공간 위치(Spatial Position)에서 특징 표현의 채널 차원을 기준으로 정규화하는 계층 정규화를 채택한다. 이러한 선택은 합성곱 특징 처리(Convolutional Feature Processing)와 트랜스포머에서 영감을 얻은 정규화 전략 사이의 관계를 단순화한다.

ConvNeXt는 잔차 블록 내부의 계산 연산 구성도 수정한다. 기존 합성곱 연산마다 정규화 및 활성화 함수를 배치하는 대신, 깊이별 합성곱, 정규화, 점별 채널 확장(Pointwise Expansion), 비선형 활성화, 점별 투영(Pointwise Projection)으로 구성되는 더욱 간결한 연산 순서를 채택한다. 이러한 구성은 불필요한 연산을 감소시키는 동시에 현대 하드웨어 실행 패턴(Modern Hardware Execution Pattern)과의 호환성을 향상시킨다.

ConvNeXt의 계층적 아키텍처는 ResNet과 유사하게 네 개의 주요 단계(Principal Stage)로 구성된다. 각 단계는 공간 해상도를 감소시키면서 더욱 추상적인 시각 표현(Abstract Visual Representation)을 점진적으로 추출한다. 초기 스템(Stem)은 비교적 큰 스트라이드(Stride)를 갖는 합성곱 연산을 통해 입력 이미지를 특징 표현으로 변환한다. 이후 단계에서는 다운샘플링 전환(Downsampling Transition)을 통해 채널 차원을 증가시키고 공간 차원을 감소시킨다.

ConvNeXt 구성(Configuration)에 따라 블록 수와 채널 차원은 달라질 수 있다. 일반적인 모델 변형으로는 ConvNeXt-Tiny, ConvNeXt-Small, ConvNeXt-Base, ConvNeXt-Large가 있다. 이러한 구성은 모델 용량(Model Capacity), 계산 요구량(Computational Requirement), 메모리 소비량(Memory Consumption) 사이에서 서로 다른 균형을 제공한다. 대형 모델은 일반적으로 더 높은 표현 용량을 제공하지만 학습과 추론을 위해 더 많은 계산 자원을 요구한다.

ConvNeXt-Tiny는 모델 계열의 주요 설계 원칙을 유지하면서 상대적으로 간결한 구현을 제공하므로 아키텍처를 연구하는 데 특히 유용하다. ConvNeXt-Base와 ConvNeXt-Large는 더 큰 특징 추출 용량(Feature Extraction Capacity)을 제공하며, 대규모 모델을 지원할 수 있는 충분한 계산 자원과 학습 데이터가 있는 경우에 더욱 적합하다. 모델 선택에서는 분류 정확도뿐만 아니라 추론 지연 시간(Inference Latency), 처리량(Throughput), 배포 제약 조건(Deployment Constraint)도 고려해야 한다.

ConvNeXt의 중요한 기여 중 하나는 신중하게 통제된 현대화 과정(Modernization Process)을 통해 CNN 성능을 크게 향상시킬 수 있음을 보여준다는 점이다. ConvNeXt의 개발은 완전히 새로운 네트워크 구조를 도입하는 대신 여러 설계 결정을 통해 ResNet 아키텍처를 점진적으로 수정하는 방식으로 진행되었다. 이러한 실험 방법론(Experimental Methodology)은 어떤 아키텍처 변경 사항이 성능 향상에 가장 크게 기여하는지 식별하는 데 도움을 주었다.

초기 ConvNeXt 연구에서는 학습 절차(Training Procedure), 거시적 네트워크 구성(Macro-Level Network Organization), 합성곱 계층 구성(Convolutional Layer Configuration), 미시적 블록 설계(Micro-Level Block Design)를 포함한 여러 설계 변경 사항을 조사하였다. 이러한 변경에는 패치화 방식의 스템(Patchify-Style Stem) 채택, 단계 비율(Stage Ratio) 변경, 합성곱 커널 크기 증가, 정규화 방식 교체, 활성화 함수 수정 등이 포함되었다. 이러한 변경 사항을 결합한 결과 대규모 이미지 인식 벤치마크(Large-Scale Image Recognition Benchmark)에서 우수한 성능을 제공하는 현대적인 합성곱 아키텍처가 탄생하였다.

ConvNeXt는 계층적 특징 표현(Hierarchical Feature Representation)을 다양한 하위 컴퓨터 비전 작업(Downstream Computer Vision Task)에 재사용할 수 있으므로 전이 학습(Transfer Learning) 측면에서도 특히 중요하다. ImageNet으로 사전 학습된 모델은 분류 헤드를 교체하고 선택된 백본 계층(Backbone Layer)을 미세 조정(Fine-Tuning)함으로써 특수 데이터셋에 적용할 수 있다. 이러한 접근 방식은 학습 요구량을 감소시키고 레이블이 지정된 데이터가 제한적인 응용 분야에 강력한 초기 가중치(Strong Initialization)를 제공한다.

객체 탐지(Object Detection)에서는 ConvNeXt를 후속 탐지 구성 요소(Detection Component)를 위한 다중 스케일 특징 맵(Multi-Scale Feature Map)을 생성하는 백본으로 활용할 수 있다. 네 개의 단계로 구성된 구조는 점진적으로 낮은 공간 해상도에서 특징 표현을 제공하므로 특징 피라미드 네트워크(Feature Pyramid Network) 및 기타 다중 스케일 특징 집계 메커니즘(Multi-Scale Feature Aggregation Mechanism)과 호환된다. 탐지 헤드(Detection Head)는 이러한 표현을 사용하여 객체 범주(Object Category), 경계 상자(Bounding Box), 신뢰도 점수(Confidence Score)를 예측할 수 있다.

의미론적 분할(Semantic Segmentation)과 인스턴스 분할(Instance Segmentation)에서 ConvNeXt는 국소적인 공간 정보(Local Spatial Information)와 점차 추상화되는 의미적 특징(Semantic Feature)을 결합하는 계층적 표현을 제공한다. 분할 아키텍처(Segmentation Architecture)는 디코더 구조(Decoder Structure)를 통해 중간 백본 출력을 통합하여 공간적 세부 정보를 복원하고 정확한 픽셀 수준 예측(Pixel-Level Prediction)을 생성할 수 있다. ConvNeXt 블록의 확장된 수용 영역(Expanded Receptive Field)은 복잡한 시각적 장면(Complex Visual Scene)에 대한 문맥적 이해(Contextual Understanding)에도 기여할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 ConvNeXt는 표면 결함 분류(Surface Defect Classification), 제품 검사(Product Inspection), 재료 인식(Material Recognition), 시각적 품질 평가(Visual Quality Assessment)와 같은 응용 분야를 지원할 수 있다. 더 큰 공간 커널(Spatial Kernel)은 확장된 질감 패턴(Extended Texture Pattern)과 이미지 영역 전반의 구조적 관계(Structural Relationship)를 추출하는 데 도움을 줄 수 있다. 그러나 실제 성능은 조명 변화(Illumination Variation), 카메라 해상도(Camera Resolution), 결함 크기(Defect Size), 사용 가능한 학습 데이터 등을 포함하는 검사 환경의 특성에 따라 달라진다.

ConvNeXt는 로봇 공학(Robotics)과 물리적 인공지능(Physical AI) 인지 시스템(Perception System)에도 통합할 수 있다. 백본이 생성하는 시각적 표현은 객체 인식(Object Recognition), 장면 이해(Scene Understanding), 기타 인지 기능(Perception Function)을 지원할 수 있다. 이러한 시스템에서 백본은 이미지 전처리(Image Preprocessing), 객체 추적(Object Tracking), 위치 추정(Localization), 센서 융합(Sensor Fusion), 계획(Planning) 구성 요소와 함께 작동해야 한다. 따라서 추론 지연 시간과 지속적인 처리량(Sustained Processing Throughput)은 필수적인 평가 기준이 된다.

ConvNeXt는 경쟁력 있는 정확도를 제공하지만 계산 특성(Computational Characteristic)을 신중하게 고려해야 한다. 대형 커널 깊이별 합성곱은 밀집 합성곱(Dense Convolution)과 비교하여 이론적인 산술 복잡성(Arithmetic Complexity)을 감소시킬 수 있지만, 실제 실행 성능은 하드웨어 지원과 메모리 접근 효율성(Memory Access Efficiency)에 따라 달라진다. 계층 정규화, 텐서 레이아웃(Tensor Layout), 연산자 융합(Operator Fusion), 활성화 메모리(Activation Memory)도 추론 속도와 전체 배포 성능(Overall Deployment Performance)에 영향을 미칠 수 있다.

배포 최적화(Deployment Optimization)는 혼합 정밀도 추론(Mixed-Precision Inference), 양자화(Quantization), 연산자 융합, 하드웨어별 실행 엔진(Hardware-Specific Execution Engine)을 포함할 수 있다. FP16과 BF16은 호환되는 가속기(Accelerator)에서 메모리 요구량을 감소시키고 처리량을 향상시킬 수 있다. INT8 양자화는 계산 및 저장 비용을 추가적으로 감소시킬 수 있지만, 정확도를 보존하기 위해 보정(Calibration)과 양자화 인식 학습(Quantization-Aware Training)이 필요할 수 있다. 이러한 최적화의 효과는 실제 벤치마킹을 통해 검증해야 한다.

ConvNeXt는 합성곱 신경망과 트랜스포머 아키텍처 사이의 관계를 이해하는 데 중요한 기준점(Reference Point)도 제공한다. 비전 트랜스포머는 토큰 기반 어텐션 메커니즘(Token-Based Attention Mechanism)에 의존하는 반면, ConvNeXt는 공간적으로 구조화된 특징 맵(Spatially Structured Feature Map)과 국소 합성곱 연산(Local Convolutional Operation)을 유지한다. 그럼에도 불구하고 더 큰 커널, 정규화 방식, 채널 처리 전략은 현대 CNN이 합성곱 계산을 포기하지 않고도 트랜스포머와 관련된 여러 설계 원칙을 통합할 수 있음을 보여준다.

ConvNeXt와 Swin Transformer의 차이는 현대 시각 백본(Modern Visual Backbone)을 비교할 때 특히 유용하다. 두 아키텍처 모두 계층적 특징 추출을 사용하며 서로 다른 공간 규모(Spatial Scale)에 걸친 정보를 포착하는 것을 목표로 한다. 그러나 ConvNeXt는 합성곱 연산을 사용하여 공간 정보를 처리하는 반면, Swin Transformer는 이동 윈도우 셀프 어텐션(Shifted-Window Self-Attention)을 사용하여 이미지 토큰 사이의 관계를 모델링한다. 두 아키텍처의 상대적인 효율성은 모델 구성, 하드웨어 특성, 대상 응용 분야의 요구사항에 따라 달라진다.

궁극적으로 ConvNeXt는 합성곱 신경망이 현대 컴퓨터 비전에서 여전히 높은 관련성을 갖는다는 사실을 보여준다. 대형 커널 깊이별 합성곱, 계층 정규화, GELU 활성화, 확장된 채널 변환(Expanded Channel Transformation), 신중하게 설계된 학습 전략을 통해 잔차 아키텍처를 현대화함으로써 ConvNeXt는 정확도와 계산 효율성 사이에서 경쟁력 있는 균형을 달성한다. ConvNeXt는 현대 CNN 연구, 전이 학습, 산업용 비전, 실제 배포 가능한 시각 인지 시스템(Deployable Visual Perception System)을 위한 중요한 아키텍처 기반을 제공한다.

## 06.06 EfficientNetV2 and NFNet [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

EfficientNetV2와 NFNet은 현대 합성곱 신경망 아키텍처(Modern Convolutional Neural Network Architecture)의 발전 과정에서 중요한 두 가지 방향을 대표한다. 두 아키텍처 계열은 계산 효율성(Computational Efficiency), 학습 안정성(Training Stability), 하드웨어 활용률(Hardware Utilization)과 관련된 실질적인 한계를 해결하면서 시각적 표현 품질(Visual Representation Quality)을 향상시키는 것을 목표로 한다. 그러나 이러한 목표에 접근하는 아키텍처 철학(Architectural Philosophy)은 서로 다르다. EfficientNetV2는 학습을 고려한 복합 스케일링(Training-Aware Compound Scaling)과 효율적인 합성곱 블록(Efficient Convolutional Block)을 강조하는 반면, NFNet은 기존의 활성화 정규화(Activation Normalization)에 의존하지 않는 고성능 잔차 학습(Residual Learning)에 중점을 둔다.

EfficientNetV2는 기존 EfficientNet 계열을 발전시킨 모델로 2021년 Google Research에 의해 소개되었다. 기존 EfficientNet은 복합 스케일링(Compound Scaling)을 통해 모델 정확도(Model Accuracy)와 계산 비용(Computational Cost) 사이에서 효과적인 균형을 달성했지만, 대규모 학습 과정에서는 아키텍처가 비효율적으로 작동할 수 있었다. 특히 깊이별 합성곱(Depthwise Convolution)과 점차 증가하는 입력 해상도(Input Resolution)가 항상 최적의 GPU 활용률이나 학습 처리량(Training Throughput)을 제공하지는 않았다.

EfficientNetV2의 개발은 추론 효율성(Inference Efficiency)과 학습 효율성(Training Efficiency)이 반드시 동일하지는 않다는 관찰에서 출발하였다. 이론적인 계산 복잡성(Theoretical Computational Complexity)이 상대적으로 낮은 연산이라도 메모리 접근 오버헤드(Memory Access Overhead), 커널 실행 비용(Kernel Launch Cost), 부족한 병렬성(Parallelism)으로 인해 비효율적으로 실행될 수 있다. 따라서 EfficientNetV2는 예측 정확도와 함께 실제 하드웨어 실행 특성(Practical Hardware Execution) 및 학습 속도(Training Speed)를 중요한 아키텍처 설계 목표로 고려한다.

EfficientNetV2의 가장 중요한 아키텍처 기여 중 하나는 일반적으로 Fused-MBConv라고 불리는 융합형 모바일 역병목 합성곱(Fused Mobile Inverted Bottleneck Convolution)의 도입이다. 기존 MBConv 블록은 채널 확장(Channel Expansion)과 공간 필터링(Spatial Filtering)을 점별 합성곱(Pointwise Convolution) 및 깊이별 합성곱으로 분리한다. 이러한 분해는 이론적인 산술적 복잡성(Arithmetic Complexity)을 감소시키지만, 결과적으로 발생하는 여러 연산의 연속적인 실행이 현대 GPU에서 항상 효율적인 실행을 보장하지는 않는다.

Fused-MBConv는 공간 합성곱(Spatial Convolution)과 채널 확장을 기존의 합성곱 연산으로 결합함으로써 이러한 한계를 해결한다. 먼저 점별 합성곱을 통해 채널을 확장하고 이후 깊이별 합성곱을 적용하는 대신, 융합 구조(Fused Structure)는 더 큰 밀집 합성곱(Dense Convolution)을 통해 이러한 변환을 수행한다. 이는 특히 특징 맵의 공간 해상도가 상대적으로 높은 초기 네트워크 단계에서 하드웨어 활용률을 향상시키고 실행 오버헤드(Execution Overhead)를 감소시킬 수 있다.

EfficientNetV2는 전체 네트워크에 하나의 블록 설계만 적용하는 대신 Fused-MBConv와 기존 MBConv 블록을 조합하여 사용한다. 초기 단계에서는 학습 처리량을 향상시키기 위해 Fused-MBConv를 자주 사용하며, 이후 공간 해상도가 감소하는 깊은 단계에서는 계산 요구량을 제어하기 위해 MBConv를 활용한다. 이러한 하이브리드 아키텍처(Hybrid Architecture)는 서로 다른 네트워크 단계가 서로 다른 계산 구조(Computational Structure)의 이점을 얻을 수 있다는 원칙을 반영한다.

합성곱 블록의 선택은 특징 맵 해상도(Feature Map Resolution)와 채널 차원(Channel Dimensionality)의 관계와 밀접하게 관련된다. 초기 단계에서는 공간적으로 큰 특징 맵과 상대적으로 적은 채널 차원을 처리하므로 밀집 합성곱이 하드웨어 실행에 효과적일 수 있다. 깊은 단계에서는 공간적으로 작은 특징 맵과 더 많은 채널을 처리하므로 깊이별 분리 합성곱(Depthwise Separable Convolution)이 더욱 유리한 계산 특성을 제공할 수 있다. EfficientNetV2는 이러한 관계를 활용하여 계산 자원을 더욱 효과적으로 배분한다.

또 다른 중요한 개선 사항은 점진적 학습(Progressive Learning)의 도입이다. 기존 학습 파이프라인(Training Pipeline)은 일반적으로 전체 학습 과정에서 고정된 이미지 해상도와 고정된 정규화 구성(Regularization Configuration)을 사용한다. 반면 EfficientNetV2는 학습이 진행됨에 따라 이미지 해상도를 점진적으로 증가시키고 정규화 강도(Regularization Strength)를 조정하는 방법을 탐구한다. 이러한 전략을 통해 초기 학습에서는 상대적으로 계산 비용이 적은 구성을 사용하고, 이후 더욱 많은 시각적 표현이 필요한 단계로 전환할 수 있다.

점진적 학습은 최적화 초기 단계에서 계산 부담(Computational Burden)을 감소시킬 수 있다. 모델은 먼저 작은 이미지 해상도를 사용하여 일반적인 시각적 표현(General Visual Representation)을 학습하고, 이후 해상도가 증가하면서 더욱 상세한 공간 정보(Spatial Information)에 적응한다. 학습 과정에서 변화하는 난이도에 따라 정규화 매개변수(Regularization Parameter)도 조정할 수 있으며, 이를 통해 최적화 속도(Optimization Speed)와 일반화 성능(Generalization Performance) 사이의 적절한 균형을 유지할 수 있다.

EfficientNetV2는 학습과 추론 사이의 실질적인 차이를 고려하는 수정된 복합 스케일링 전략(Revised Compound Scaling Strategy)도 도입한다. 기존 EfficientNet 스케일링 방법론은 계산 제약 조건 아래에서 네트워크 깊이, 너비, 이미지 해상도를 공동으로 조정한다. EfficientNetV2는 이론적인 부동소수점 연산량(Floating-Point Operations)만으로 모델 비용을 충분히 설명할 수 있다고 가정하는 대신, 학습 효율성과 하드웨어 동작 특성(Hardware Behavior)을 고려하도록 이러한 접근 방식을 수정한다.

EfficientNetV2 계열은 서로 다른 계산 요구사항을 위해 설계된 소형 구성과 함께 EfficientNetV2-S, EfficientNetV2-M, EfficientNetV2-L을 포함한다. 이러한 모델은 매개변수 수(Parameter Count), 입력 해상도, 학습 속도, 예측 정확도 사이에서 서로 다른 균형을 제공한다. 대형 모델은 일반적으로 더 많은 계산 자원을 요구하지만, 충분한 학습 데이터와 하드웨어가 확보된 경우 더욱 강력한 특징 추출 능력(Feature Extraction Capacity)을 제공할 수 있다.

EfficientNetV2-S는 정확도와 계산 효율성 사이의 균형이 필요한 응용 분야에서 실용적인 구성으로 자주 고려된다. EfficientNetV2-M과 EfficientNetV2-L은 점진적으로 더 큰 모델 용량(Model Capacity)을 제공하며 계산 집약적인 환경에 더욱 적합하다. 적절한 모델 변형은 데이터셋 크기(Dataset Size), 대상 이미지 해상도(Target Image Resolution), 사용 가능한 가속기 메모리(Accelerator Memory), 허용 가능한 추론 지연 시간(Inference Latency)에 따라 결정된다.

EfficientNetV2의 아키텍처 구성은 이전 모델의 계층적 특징 추출 원칙(Hierarchical Feature Extraction Principle)을 유지한다. 초기 단계에서는 저수준 시각 패턴(Low-Level Visual Pattern)을 추출하고, 중간 단계에서는 이러한 패턴을 더욱 복잡한 구조로 결합하며, 깊은 단계에서는 점차 추상화된 의미적 표현(Abstract Semantic Representation)을 생성한다. 이러한 구조는 이미지 분류(Image Classification)를 지원하는 동시에 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation), 기타 컴퓨터 비전 응용 분야에 백본을 적용할 수 있도록 한다.

EfficientNetV2는 또한 기존 EfficientNet 설계의 중요한 구성 요소를 유지한다. 여기에는 역병목 구조(Inverted Bottleneck Structure), 깊이별 분리 합성곱, 일부 블록에 적용되는 채널 어텐션 메커니즘(Channel Attention Mechanism)이 포함된다. 이러한 구성 요소는 효율적인 공간 특징 추출(Spatial Feature Extraction)과 적응형 채널 재조정(Adaptive Channel Recalibration)을 제공한다. 기존 구성 요소와 재설계된 연산의 결합을 통해 EfficientNetV2는 실제 학습 성능을 향상시키면서 기존 아키텍처의 장점을 유지한다.

NFNet(Normalizer-Free Network)은 합성곱 신경망 학습을 개선하기 위한 또 다른 접근 방식을 대표한다. DeepMind의 연구자들에 의해 개발되어 2021년에 소개된 NFNet은 배치 정규화(Batch Normalization)와 같은 기존 활성화 정규화 계층(Activation Normalization Layer) 없이도 고성능 잔차 신경망(High-Performance Residual Network)을 학습할 수 있는지를 탐구한다. 핵심 목표는 배치 통계(Batch Statistics)와 정규화 관련 계산 연산(Normalization-Related Computational Operation)에 대한 의존성을 줄이면서 우수한 예측 성능을 달성하는 것이다.

배치 정규화는 전통적으로 깊은 CNN 아키텍처의 중요한 구성 요소였다. 배치 정규화는 미니배치(Mini-Batch)에서 계산된 통계 정보를 사용하여 중간 활성화 분포(Intermediate Activation Distribution)를 정규화함으로써 학습을 안정화한다. 이 과정은 최적화를 개선하고 더 높은 학습률(Learning Rate)을 사용할 수 있도록 한다. 그러나 배치 크기(Batch Size), 이동 통계량(Running Statistics), 학습 및 추론 과정에서의 추가 계산에 대한 의존성도 발생시킨다.

NFNet은 신중하게 설계된 잔차 스케일링(Residual Scaling)과 제어된 활성화 크기(Controlled Activation Magnitude)를 기반으로 하는 대안적인 전략을 탐구한다. 모든 중간 특징 표현(Intermediate Feature Representation)을 정규화하는 대신, 깊은 잔차 신경망을 통해 안정적인 신호 전파(Stable Signal Propagation)를 유지하기 위한 아키텍처 기법을 사용한다. 이러한 접근 방식은 효과적인 기울기 동작(Gradient Behavior)을 유지하면서 기존 활성화 정규화에 대한 필요성을 감소시킨다.

NFNet의 핵심 구성 요소는 스케일 가중치 표준화(Scaled Weight Standardization)의 사용이다. 가중치 표준화(Weight Standardization)는 합성곱 연산을 적용하기 전에 통계적 특성에 따라 합성곱 필터 가중치(Convolutional Filter Weight)를 조정한다. 이를 통해 중간 활성화의 크기를 제어하고 모든 합성곱 계층 이후에 배치 정규화를 적용하지 않고도 더욱 안정적인 최적화를 지원한다.

가중치 표준화는 신중하게 선택된 잔차 스케일링 계수(Residual Scaling Coefficient)와 결합된다. 깊은 잔차 신경망에서는 변환된 특징 표현을 반복적으로 더하는 과정에서 연속적인 블록을 통해 정보가 전파됨에 따라 활성화 크기가 증가할 수 있다. NFNet은 잔차 변환을 스케일링하고 개별 계산 분기(Computational Branch)의 기여도를 조절함으로써 이러한 동작을 제어한다.

NFNet은 또한 일반적으로 AGC라고 약칭되는 적응형 기울기 클리핑(Adaptive Gradient Clipping)을 사용한다. 기존 기울기 클리핑(Gradient Clipping)은 일반적으로 고정된 임계값에 따라 기울기를 제한하지만, 적응형 기울기 클리핑은 매개변수 크기(Parameter Magnitude)와 이에 대응하는 기울기 사이의 관계를 고려한다. 이 방법은 비정상적으로 큰 기울기 업데이트가 학습을 불안정하게 만드는 것을 방지하면서 서로 다른 매개변수 그룹이 적절한 업데이트 크기를 유지할 수 있도록 한다.

적응형 기울기 클리핑은 기존 활성화 정규화 없이 대규모 잔차 신경망을 학습할 때 특히 중요하다. 이는 최적화 불안정성(Optimization Instability)을 제어하기 위한 추가적인 메커니즘을 제공하며 상대적으로 높은 학습률의 사용을 지원한다. 가중치 표준화 및 잔차 스케일링과 결합되어 NFNet 아키텍처의 안정적인 학습 동작(Stable Training Behavior)에 기여한다.

NFNet 계열은 서로 다른 깊이와 계산 용량(Computational Capacity)을 갖는 여러 구성으로 이루어진다. 이러한 변형은 다양한 정확도와 자원 요구사항을 지원하도록 설계되었다. 아키텍처는 잔차 합성곱 신경망(Residual Convolutional Neural Network)의 계층적 구조를 유지하면서 내부 연산과 최적화 절차(Optimization Procedure)를 수정하여 기존 활성화 정규화에 대한 의존성을 제거한다.

NFNet 아키텍처는 일반적으로 병목 잔차 블록(Bottleneck Residual Block)과 신중하게 구성된 합성곱 연산을 사용한다. 설계의 핵심은 효율적인 특징 변환(Feature Transformation)과 네트워크 깊이 전반에 걸친 안정적인 정보 전파(Stable Information Propagation)에 있다. 배치 정규화가 없다는 점은 추론의 일부 측면을 단순화할 수 있지만, 학습 과정에서는 초기화(Initialization), 학습률, 잔차 스케일링, 기울기 동작에 대한 세심한 제어가 필요하다.

NFNet의 주요 개발 동기는 정규화 관련 연산(Normalization-Related Operation)을 제거함으로써 학습과 추론 효율성을 향상시킬 가능성에 있다. 기존 정규화 계층은 특히 분산 학습 환경(Distributed Training Environment)에서 추가적인 메모리 트래픽(Memory Traffic)과 동기화 요구사항(Synchronization Requirement)을 발생시킬 수 있다. 이러한 연산을 제거하면 실행 구조를 단순화하고 배치 수준의 통계 계산에 대한 의존성을 감소시킬 수 있다. 다만 실제 성능 향상 정도는 하드웨어와 구현 방식에 따라 달라진다.

따라서 EfficientNetV2와 NFNet은 현대 CNN 최적화를 위한 서로 다른 두 가지 접근 방식을 대표한다. EfficientNetV2는 계산 블록을 재설계하고 하드웨어 특성에 따라 학습 과정을 조정함으로써 실제 효율성을 향상시킨다. NFNet은 가중치 표준화, 잔차 스케일링, 적응형 기울기 클리핑을 통해 최적화 안정성(Optimization Stability)에 중점을 두며 기존 활성화 정규화에 대한 의존성을 감소시킨다.

두 아키텍처 모두 전이 학습(Transfer Learning) 측면에서 높은 활용 가치를 갖는다. 대규모 데이터셋에서 사전 학습된 모델은 특수한 분류 및 인식 작업(Specialized Classification and Recognition Task)을 위한 재사용 가능한 시각적 표현(Reusable Visual Representation)을 제공할 수 있다. 선택된 백본 단계를 미세 조정함으로써 개발자는 제한된 레이블 데이터(Labeled Data)를 사용하여 이러한 아키텍처를 산업 검사(Industrial Inspection), 의료 영상(Medical Imaging), 농업 모니터링(Agricultural Monitoring), 자율주행(Autonomous Driving), 로봇 공학(Robotics) 응용 분야에 적용할 수 있다.

객체 탐지(Object Detection)에서는 EfficientNetV2와 NFNet을 다단계 탐지 아키텍처(Multi-Stage Detection Architecture) 내부의 특징 추출 백본(Feature Extraction Backbone)으로 사용할 수 있다. 계층적 특징 맵(Hierarchical Feature Map)은 특징 피라미드 네트워크(Feature Pyramid Network), 영역 제안 네트워크(Region Proposal Network), 탐지 헤드(Detection Head)와 통합될 수 있다. 백본 선택에서는 분류 성능만이 아니라 탐지 정확도(Detection Accuracy), 특징 맵 호환성(Feature Map Compatibility), 메모리 소비량, 추론 지연 시간을 고려해야 한다.

분할 응용 분야(Segmentation Application)에서 두 아키텍처 계열은 공간적 세부 정보(Spatial Detail)와 의미적 추상화(Semantic Abstraction)를 결합하는 다중 수준 시각 표현(Multi-Level Visual Representation)을 제공할 수 있다. 디코더 아키텍처(Decoder Architecture)는 서로 다른 백본 단계의 특징을 통합하여 공간 해상도를 복원하고 픽셀 수준 예측(Pixel-Level Prediction)을 생성할 수 있다. 산업 검사에서 이러한 기능은 표면 결함을 탐지하고 불규칙한 재료 경계를 식별하며 복잡한 객체 구조를 인식하는 데 유용하다.

로봇 공학과 물리적 인공지능 시스템(Physical AI System)에서 이러한 아키텍처는 서로 다른 계산 환경에서 시각적 인지(Visual Perception)를 지원할 수 있다. 학습 처리량과 균형 잡힌 추론 성능이 중요한 경우 EfficientNetV2가 적합할 수 있으며, 안정적인 대규모 학습과 정규화 독립적인 최적화(Normalization-Independent Optimization)가 중요한 환경에서는 NFNet이 매력적인 선택이 될 수 있다. 그러나 실제 배포 적합성(Deployment Suitability)은 응용 분야별 벤치마킹(Application-Specific Benchmarking)을 통해 결정해야 한다.

두 아키텍처 계열 모두 하드웨어 인식 평가(Hardware-Aware Evaluation)가 필수적이다. 매개변수 수와 부동소수점 연산량은 유용한 이론적 지표를 제공하지만 실제 실행 성능을 완전히 설명하지는 못한다. 추론 지연 시간, 처리량, 활성화 메모리(Activation Memory), 메모리 대역폭(Memory Bandwidth), 전력 소비량(Power Consumption), 지속적인 열 동작(Sustained Thermal Behavior)도 함께 측정해야 한다. 이러한 요소는 엣지 컴퓨팅 시스템(Edge Computing System)과 임베디드 AI 플랫폼(Embedded AI Platform)에서 특히 중요하다.

양자화(Quantization)와 저정밀도 실행(Reduced-Precision Execution)은 배포 최적화를 위한 추가적인 기회를 제공한다. EfficientNetV2는 호환되는 가속기에서 FP16, BF16, INT8 실행의 이점을 얻을 수 있다. NFNet 역시 저정밀도 추론에 맞게 조정할 수 있지만, 모델 변환 과정에서 수치적 안정성(Numerical Stability)과 가중치 표준화의 동작을 신중하게 평가해야 한다. 배포 환경에 따라 보정(Calibration)과 양자화 인식 학습(Quantization-Aware Training)이 필요할 수 있다.

EfficientNetV2와 NFNet의 비교는 현대 백본 개발(Modern Backbone Development)이 단순히 아키텍처 정확도를 향상시키는 것 이상을 포함한다는 점을 보여준다. EfficientNetV2는 계산 구조(Computational Structure), 학습 처리량, 이미지 해상도 사이의 관계를 강조한다. NFNet은 기존 활성화 정규화에 의존하지 않고도 신중하게 제어된 신호 전파(Controlled Signal Propagation)를 통해 최적화 안정성을 달성할 수 있음을 보여준다. 두 접근 방식은 현대 합성곱 신경망의 설계 가능성을 확장한다.

궁극적으로 EfficientNetV2와 NFNet은 현대 컴퓨터 비전 시스템(Modern Computer Vision System)을 위한 상호 보완적인 기반을 제공한다. EfficientNetV2는 하드웨어 인식 블록 선택(Hardware-Aware Block Selection), 융합 합성곱(Fused Convolution), 점진적 학습(Progressive Learning)이 실제 학습 효율성을 어떻게 향상시킬 수 있는지를 보여준다. NFNet은 가중치 표준화, 잔차 스케일링, 적응형 기울기 클리핑이 기존 정규화 계층 없이도 깊은 잔차 학습을 지원할 수 있음을 보여준다. 두 아키텍처는 효율적이고 확장 가능하며 실제 배포가 가능한 합성곱 신경망 설계(Efficient, Scalable, and Deployable Convolutional Neural Network Design)의 중요한 발전을 대표한다.

## 06.07 CNN vs Vision Transformer Backbones

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(CNN) 백본(Backbone)과 비전 트랜스포머(Vision Transformer, ViT) 백본은 현대 컴퓨터 비전(Computer Vision)에서 시각적 특징 추출(Visual Feature Extraction)을 위한 두 가지 주요 아키텍처 접근 방식이다. 두 방식 모두 입력 이미지를 분류(Classification), 객체 탐지(Object Detection), 분할(Segmentation), 기타 시각적 인식 작업(Visual Recognition Task)을 지원하는 의미 있는 표현(Meaningful Representation)으로 변환하도록 설계되었다. 그러나 공간 정보를 처리하는 방식, 시각 요소 사이의 관계를 모델링하는 방식, 계산 자원을 배분하는 방식에서 근본적인 차이가 있다.

CNN 아키텍처는 합성곱 연산(Convolutional Operation)이 국소적인 시각 패턴(Local Visual Pattern)을 추출하는 효과적인 메커니즘을 제공하기 때문에 역사적으로 컴퓨터 비전을 주도해 왔다. 공간적으로 공유되는 필터(Spatially Shared Filter)를 통해 CNN은 에지(Edge), 질감(Texture), 형태(Shape), 점차 복잡해지는 객체 구조(Object Structure)를 식별한다. 계층적 특징 추출 과정(Hierarchical Feature Extraction Process)은 저수준 시각 정보를 고수준 의미 표현(High-Level Semantic Representation)으로 점진적으로 변환하며, 이를 통해 다양한 이미지 이해 응용 분야(Image Understanding Application)에서 효과적으로 활용될 수 있다.

비전 트랜스포머는 자연어 처리(Natural Language Processing)를 위해 처음 개발된 트랜스포머 아키텍처(Transformer Architecture)를 기반으로 하는 대안적인 접근 방식을 도입한다. 주로 국소적인 합성곱 연산에 의존하는 대신, 비전 트랜스포머는 이미지를 더 작은 패치(Patch)로 분할하고 이를 시각적 토큰(Visual Token)의 시퀀스로 표현한다. 이후 셀프 어텐션 메커니즘(Self-Attention Mechanism)을 통해 이러한 토큰 사이의 관계를 모델링하여 서로 다른 공간 위치의 정보를 통합한다.

CNN과 비전 트랜스포머 백본의 근본적인 차이는 귀납적 편향(Inductive Bias)에 있다. CNN은 이미지 구조에 대한 가정을 아키텍처 내부에 직접 반영한다. 국소 연결성(Local Connectivity), 공간적 가중치 공유(Spatial Weight Sharing), 이동 관련 특성(Translation-Related Property)은 네트워크가 상대적으로 제한된 데이터셋에서도 유용한 시각적 표현을 학습할 수 있도록 돕는 강력한 귀납적 편향을 제공한다. 반면 비전 트랜스포머는 사전에 정의된 공간적 가정에 대한 의존성이 상대적으로 낮으며, 학습 데이터를 통해 더욱 광범위한 관계를 직접 학습할 수 있다.

국소성(Locality)은 합성곱 신경망에서 가장 중요한 귀납적 편향 중 하나이다. 합성곱 필터는 제한된 공간 영역을 처리하므로 초기 계층에서 에지와 모서리(Corner) 같은 국소 패턴을 인식할 수 있다. 더 깊은 계층에서는 이러한 국소 응답을 더욱 복잡한 구조로 결합한다. 이러한 점진적인 구성은 시각 정보의 계층적 특성을 반영하며 공간 표현(Spatial Representation)을 학습하기 위한 효과적인 메커니즘을 제공한다.

가중치 공유(Weight Sharing)는 CNN의 또 다른 근본적인 특성이다. 합성곱 커널은 학습된 동일한 매개변수 집합을 서로 다른 공간 위치에 적용한다. 이는 완전 연결 연산(Fully Connected Operation)과 비교하여 학습 가능한 매개변수(Trainable Parameter)의 수를 감소시키며, 이미지 내 서로 다른 위치에서 동일한 시각 패턴을 인식할 수 있도록 한다. 결과적으로 CNN은 특히 학습 데이터셋이 상대적으로 작은 경우 높은 데이터 효율성(Data Efficiency)을 달성할 수 있다.

비전 트랜스포머는 패치 임베딩(Patch Embedding)을 사용하여 이미지를 토큰 시퀀스로 변환한다. 입력 이미지는 고정된 크기의 패치로 분할되며, 각 패치는 평탄화(Flattening)된 후 지정된 임베딩 차원(Embedding Dimension)을 갖는 특징 벡터(Feature Vector)로 투영된다. 이러한 임베딩에는 위치 정보(Positional Information)가 추가되어 모델이 공간적 위치를 구분하고 이미지 패치의 배열에 관한 정보를 유지할 수 있도록 한다.

셀프 어텐션은 비전 트랜스포머의 핵심 계산 메커니즘(Central Computational Mechanism)이다. 각 토큰은 질의(Query), 키(Key), 값(Value) 표현을 생성하며, 이를 사용하여 다른 모든 토큰과의 관계를 계산한다. 어텐션 가중치(Attention Weight)는 서로 다른 위치의 정보가 각 출력 표현에 얼마나 기여하는지를 결정한다. 이러한 메커니즘을 통해 네트워크는 여러 개의 순차적인 합성곱 계층을 거치지 않고도 장거리 공간 의존성(Long-Range Spatial Dependency)을 모델링할 수 있다.

다중 헤드 셀프 어텐션(Multi-Head Self-Attention)은 여러 어텐션 연산을 병렬로 수행하여 이러한 메커니즘을 확장한다. 각 어텐션 헤드(Attention Head)는 시각적 토큰 사이의 서로 다른 관계를 학습할 수 있으며, 이를 통해 구별되는 공간적 패턴이나 의미적 패턴을 포착할 수 있다. 생성된 표현은 투영 계층(Projection Layer)을 통해 결합되며, 이를 통해 네트워크는 하나의 트랜스포머 블록(Transformer Block) 내부에서 여러 형태의 문맥 정보를 통합할 수 있다.

표준 비전 트랜스포머 블록(Standard Vision Transformer Block)은 다층 퍼셉트론(Multilayer Perceptron), 잔차 연결(Residual Connection), 계층 정규화(Layer Normalization)도 포함한다. 다층 퍼셉트론은 완전 연결 계층과 비선형 활성화 함수(Nonlinear Activation Function)를 통해 토큰 표현을 변환한다. 잔차 연결은 안정적인 기울기 전파(Gradient Propagation)를 지원하며, 계층 정규화는 최적화 과정에서 토큰 특징의 분포를 안정화한다. 이러한 구성 요소는 여러 트랜스포머 블록에서 반복되어 깊은 시각적 표현 네트워크(Visual Representation Network)를 형성한다.

최초의 비전 트랜스포머는 충분히 큰 데이터셋에서 사전 학습(Pretraining)할 경우 비교적 단순한 트랜스포머 아키텍처도 경쟁력 있는 이미지 분류 성능(Image Classification Performance)을 달성할 수 있음을 보여주었다. 이러한 결과는 고품질 시각적 인식을 위해 합성곱 연산이 반드시 필요하다는 기존 가정에 도전하였다. 또한 대규모 사전 학습(Large-Scale Pretraining)이 트랜스포머 기반 시각 백본의 효과를 결정하는 주요 요소임을 확립하였다.

CNN과 표준 비전 트랜스포머 사이의 중요한 차이 중 하나는 계산 복잡성(Computational Complexity)이다. 기존 합성곱 연산은 국소 필터와 매개변수 공유를 사용하기 때문에 일반적으로 이미지 해상도에 따라 효율적으로 확장된다. 반면 표준 전역 셀프 어텐션(Global Self-Attention)은 모든 시각적 토큰 쌍 사이의 관계를 계산해야 한다. 따라서 토큰 수가 증가함에 따라 계산량과 메모리 요구량이 대략 이차적으로 증가한다.

시각적 토큰의 수는 입력 이미지 해상도와 패치 크기(Patch Size)에 따라 결정된다. 작은 패치는 더 많은 공간적 세부 정보를 보존하지만 토큰 수를 증가시켜 전역 어텐션의 계산 비용을 크게 높인다. 큰 패치는 계산 요구량을 감소시키지만 세밀한 공간 정보를 손실시킬 수 있다. 따라서 적절한 패치 크기를 선택하려면 시각적 세부 정보, 계산 복잡성, 후속 작업(Downstream Task)의 요구사항 사이에서 균형을 고려해야 한다.

계층적 비전 트랜스포머(Hierarchical Vision Transformer)는 표준 전역 어텐션과 관련된 일부 한계를 해결한다. 이러한 아키텍처는 네트워크 전체에서 일정한 토큰 해상도를 유지하는 대신 공간 해상도를 점진적으로 감소시키고 특징 차원(Feature Dimensionality)을 증가시킨다. 이러한 구성은 기존 CNN 백본이 생성하는 표현과 유사한 다중 스케일 특징 표현(Multi-Scale Feature Representation)을 생성한다.

스윈 트랜스포머(Swin Transformer)는 계층적 비전 트랜스포머의 중요한 사례이다. 스윈 트랜스포머는 시각적 토큰을 국소 윈도우(Local Window)로 분할하고 각 윈도우 내부에서 셀프 어텐션을 계산한다. 이후 계층에서 이동 윈도우 연산(Shifted-Window Operation)을 적용하면 인접한 윈도우 사이에서 정보가 교환될 수 있다. 이러한 설계는 더 넓은 이미지 영역에 걸친 관계를 모델링하는 능력을 유지하면서 전역 어텐션의 계산 복잡성을 감소시킨다.

스윈 트랜스포머의 계층적 구조는 객체 탐지와 분할에 특히 적합하다. 다중 해상도 특징 맵(Multi-Resolution Feature Map)은 특징 피라미드 네트워크(Feature Pyramid Network), 탐지 헤드(Detection Head), 분할 디코더(Segmentation Decoder)와 통합할 수 있다. 주로 단일 해상도의 토큰 시퀀스를 생성하는 최초의 비전 트랜스포머와 달리, 계층적 트랜스포머 아키텍처는 다중 스케일 컴퓨터 비전 파이프라인(Multi-Scale Computer Vision Pipeline)과 자연스럽게 호환되는 중간 표현(Intermediate Representation)을 제공한다.

현대 CNN 아키텍처 역시 트랜스포머와 관련된 설계 원칙을 통합하면서 발전해 왔다. ConvNeXt는 더 큰 깊이별 합성곱 커널(Larger Depthwise Convolution Kernel), 수정된 정규화 전략(Revised Normalization Strategy), 확장된 채널 변환(Expanded Channel Transformation), 현대적인 학습 절차(Modern Training Procedure)를 통해 기존 합성곱 신경망이 경쟁력 있는 성능을 달성할 수 있음을 보여준다. 이러한 변경은 CNN의 계산적 특성을 유지하면서 합성곱 기반 아키텍처와 어텐션 기반 아키텍처 사이의 성능 차이를 줄인다.

ConvNeXt와 비전 트랜스포머 아키텍처의 비교는 CNN과 트랜스포머의 차이가 단순히 어떤 연산이 더 강력한가의 문제가 아니라는 점을 보여준다. 아키텍처 구성, 학습 데이터, 최적화 절차, 계산 자원, 하드웨어 특성은 모두 모델 성능에 영향을 미친다. 현대 합성곱 신경망과 트랜스포머 백본은 계층적 특징 추출, 잔차 학습, 계층 정규화와 같은 설계 개념을 점차 공유하고 있다.

학습 데이터 요구량(Training Data Requirement)은 또 다른 중요한 차이점이다. CNN은 아키텍처의 귀납적 편향이 가능한 시각적 표현의 범위를 제한하기 때문에 중간 규모의 데이터셋에서도 효과적으로 작동하는 경우가 많다. 반면 비전 트랜스포머는 내장된 공간적 가정이 상대적으로 약하므로 효과적인 시각적 관계를 학습하기 위해 더 많은 학습 사례가 필요하며, 일반적으로 대규모 사전 학습의 이점을 크게 얻는다.

그러나 데이터 효율성(Data Efficiency)의 차이가 절대적인 것은 아니다. 현대 비전 트랜스포머는 전이 학습(Transfer Learning), 데이터 증강(Data Augmentation), 정규화(Regularization), 자기지도 사전 학습(Self-Supervised Pretraining)을 통해 작은 데이터셋에서도 우수한 성능을 달성할 수 있다. 마찬가지로 현대 CNN 아키텍처도 대규모 데이터셋과 고급 최적화 기법의 이점을 얻는다. 두 아키텍처의 실제 데이터 요구량은 모델 크기, 학습 전략, 작업 복잡성, 사용 가능한 데이터의 품질에 따라 달라진다.

자기지도 학습(Self-Supervised Learning)은 트랜스포머 기반 시각적 표현 학습(Visual Representation Learning)에서 특히 중요해졌다. DINO, DINOv2, MAE, 대조 학습(Contrastive Learning) 방식과 같은 방법은 완전한 수동 주석(Manual Annotation) 없이도 이미지로부터 유용한 시각적 표현을 학습할 수 있도록 한다. 이후 이러한 사전 학습 표현은 분류, 탐지, 분할, 이미지 검색(Image Retrieval) 작업으로 전이할 수 있다.

CNN 백본은 엣지 컴퓨팅(Edge Computing)과 임베디드 AI 시스템(Embedded AI System)에서 여전히 매우 매력적이다. CNN의 국소 합성곱 연산은 GPU, 모바일 프로세서(Mobile Processor), 전용 추론 가속기(Dedicated Inference Accelerator)에서 폭넓게 지원된다. MobileNet, EfficientNet, RegNet과 같은 아키텍처는 제한된 메모리, 전력, 계산 예산(Computational Budget)에서 효율적인 특징 추출을 제공한다. 예측 가능한 계산 구조(Predictable Computational Structure)는 실시간 시각 인식(Real-Time Visual Perception) 응용 분야에서 유용하다.

비전 트랜스포머의 배포 효율성도 최적화된 어텐션 구현(Optimized Attention Implementation), 저정밀도 계산(Reduced-Precision Computation), 토큰 감소(Token Reduction), 하드웨어별 실행 엔진(Hardware-Specific Execution Engine)을 통해 크게 개선되었다. FlashAttention과 같은 기술은 어텐션 계산과 관련된 메모리 트래픽을 감소시키며, 효율적인 계층적 아키텍처는 깊은 단계에서 처리되는 토큰 수를 줄인다. 그럼에도 실제 배포 비용은 입력 해상도, 토큰 수, 모델 구성, 하드웨어 지원에 따라 달라진다.

실시간 응용 분야(Real-Time Application)에서는 실제 운영 조건(Realistic Operating Condition)에서 추론 지연 시간과 처리량을 평가해야 한다. 이론적인 부동소수점 연산량(Floating-Point Operations)이 적은 모델이 특정 프로세서에서 반드시 더 낮은 지연 시간을 달성하는 것은 아니다. 메모리 대역폭, 커널 구현, 텐서 레이아웃(Tensor Layout), 배치 크기(Batch Size), 연산자 융합(Operator Fusion), 가속기 활용률(Accelerator Utilization)은 실행 성능에 상당한 영향을 미칠 수 있다. 따라서 CNN과 비전 트랜스포머 백본은 실제 배포 대상 하드웨어에서 측정한 결과를 바탕으로 비교해야 한다.

전이 학습(Transfer Learning)은 두 아키텍처 계열이 공유하는 중요한 기능이다. ImageNet으로 사전 학습된 CNN 백본은 특수 응용 분야에 맞게 조정할 수 있는 계층적 시각 특징(Hierarchical Visual Feature)을 제공한다. 지도 학습(Supervised Learning) 또는 자기지도 학습을 통해 사전 학습된 비전 트랜스포머 백본은 다양한 후속 작업을 지원하는 토큰 수준 표현(Token-Level Representation)을 제공한다. 두 접근 방식의 효과는 사전 학습 데이터와 대상 응용 분야 사이의 유사성에 따라 달라진다.

객체 탐지(Object Detection)에서 CNN 백본은 다중 스케일 객체 표현(Multi-Scale Object Representation)을 생성하기 위해 특징 피라미드 네트워크와 탐지 헤드에 자주 결합된다. 스윈 트랜스포머와 같은 계층적 아키텍처를 사용하면 트랜스포머 백본도 유사한 다중 스케일 특징을 제공할 수 있다. 탐지 시스템은 객체 특징과 문맥 정보(Contextual Information) 사이의 관계를 개선하기 위해 트랜스포머 기반 어텐션 모듈(Attention Module)을 추가로 통합할 수도 있다.

의미론적 분할(Semantic Segmentation)에서 CNN은 디코더 아키텍처를 통해 점진적으로 결합할 수 있는 공간적으로 구조화된 특징 맵(Spatially Structured Feature Map)을 제공한다. 비전 트랜스포머는 국소적인 외형은 유사하지만 장면 내 관계가 서로 다른 객체를 구분하는 데 도움이 되는 전역 문맥 표현(Global Contextual Representation)을 제공한다. 하이브리드 분할 아키텍처(Hybrid Segmentation Architecture)는 두 접근 방식의 장점을 활용하기 위해 합성곱 특징 추출과 트랜스포머 기반 문맥 처리를 결합한다.

산업용 컴퓨터 비전(Industrial Computer Vision)은 이러한 아키텍처를 실제 환경에서 비교할 수 있는 중요한 응용 분야이다. CNN은 제조 이미지(Manufacturing Image)에서 국소 결함(Local Defect), 질감 변화(Texture Variation), 기하학적 패턴(Geometric Pattern)을 효율적으로 식별할 수 있다. 비전 트랜스포머는 결함 인식에 서로 멀리 떨어진 이미지 영역 사이의 관계나 복잡한 전역 구조(Complex Global Structure)에 대한 이해가 필요한 경우 이점을 제공할 수 있다. 적절한 아키텍처는 결함 특성, 이미지 해상도, 데이터셋 크기, 추론 제약 조건, 인식 오류의 결과에 따라 결정된다.

로봇 공학(Robotics)과 물리적 인공지능 시스템(Physical AI System)에서 백본 선택은 이미지 분류 정확도 이상의 요소를 고려해야 한다. 시각적 인식(Visual Perception)은 카메라, 객체 추적, 위치 추정(Localization), 깊이 추정(Depth Estimation), 센서 융합(Sensor Fusion), 경로 및 동작 계획(Motion Planning), 제어(Control)를 포함하는 더 큰 시스템의 일부로 작동한다. 선택된 백본은 전체 인지 파이프라인(Complete Perception Pipeline)의 지연 시간, 메모리, 에너지 제약을 충족하면서 충분히 신뢰할 수 있는 시각적 특징을 제공해야 한다.

하이브리드 CNN-트랜스포머 아키텍처(Hybrid CNN-Transformer Architecture)는 또 다른 설계 가능성을 제공한다. 합성곱 계층은 국소적인 시각 특징(Local Visual Feature)을 효율적으로 추출하고, 트랜스포머 블록은 공간 영역 전반에 걸쳐 더 광범위한 문맥 정보를 통합할 수 있다. 이러한 조합은 세밀한 국소 인식과 전역적인 장면 이해(Global Scene Understanding)를 모두 요구하는 응용 분야에서 특히 유용하다. 하이브리드 아키텍처는 시각 처리의 서로 다른 단계에 계산 자원을 배분할 수 있는 유연성도 제공한다.

CNN과 비전 트랜스포머 백본 사이의 선택은 궁극적으로 아키텍처 유행이 아니라 측정 가능한 응용 요구사항(Application Requirement)을 기반으로 이루어져야 한다. 계산 효율성, 데이터 효율성, 예측 가능한 지연 시간, 임베디드 배포가 우선순위인 경우 CNN이 여전히 매력적이다. 대규모 사전 학습, 전역 문맥 모델링(Global Context Modeling), 시각 요소 사이의 복잡한 관계가 중요한 경우에는 비전 트랜스포머가 특히 유용하다.

궁극적으로 CNN과 비전 트랜스포머 백본은 상호 배타적인 기술이 아니라 시각적 표현 학습(Visual Representation Learning)을 위한 상호 보완적인 접근 방식이다. CNN은 강력한 공간적 귀납 편향(Spatial Inductive Bias)과 효율적인 국소 특징 추출을 제공하는 반면, 비전 트랜스포머는 셀프 어텐션을 통해 유연한 전역 관계 모델링(Global Relationship Modeling)을 제공한다. 현대 아키텍처는 이러한 원칙을 점차 결합하고 있으며, 이를 통해 분류, 탐지, 분할, 산업 검사, 로봇 공학, 대규모 물리적 인공지능 시스템을 위한 더욱 적응력 있는 시각 백본을 만들어 가고 있다.
