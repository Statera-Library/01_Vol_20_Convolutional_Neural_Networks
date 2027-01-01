**Volume 20. Convolutional Neural Networks**

# 04. CNN Fundamentals

## 04.00 CNN Block Structure

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(Convolutional Neural Network, CNN) 블록(Block)은 일련의 유기적으로 연결된 신경망 연산(Neural Network Operations)을 통해 입력 데이터를 점차 의미 있는 특징 표현(Feature Representation)으로 변환하는 기본적인 아키텍처 단위(Architectural Unit)이다. CNN 블록은 합성곱(Convolution), 활성화(Activation), 정규화(Normalization), 풀링(Pooling)을 독립적인 처리 과정으로 취급하는 대신, 계층적 시각 학습(Hierarchical Visual Learning)을 지원하도록 설계된 재사용 가능한 연산 구조(Computational Structure)로 통합한다.

CNN 블록의 주요 목적은 특징 표현의 차원(Dimensionality)과 계산 복잡도(Computational Complexity)를 제어하면서 관련 공간 정보(Spatial Information)를 추출하는 것이다. 일반적인 신경망(Neural Network)은 평탄화된 입력 벡터(Flattened Input Vector)를 처리하는 경우가 많지만, CNN 블록은 인접한 픽셀(Pixel) 또는 특징 요소(Feature Element) 사이의 공간적 관계(Spatial Relationship)를 보존한다. 이러한 구조적 특성은 이미지 및 기타 공간적으로 구성된 데이터의 특징적인 패턴(Pattern)을 효율적으로 학습할 수 있도록 한다.

전통적인 CNN 블록은 일반적으로 합성곱 계층(Convolutional Layer), 활성화 함수(Activation Function), 그리고 필요한 경우 풀링 연산(Pooling Operation)으로 구성된다. 현대적인 구현에서는 학습 안정성(Training Stability)과 최적화 효율성(Optimization Efficiency)을 향상하기 위해 정규화 계층(Normalization Layer)을 포함하는 경우가 많다. 구체적인 연산 배치는 아키텍처마다 다르지만, 기본적인 목적은 연속적인 연산을 통해 입력 특징(Input Feature)을 더욱 풍부한 정보를 포함하는 표현으로 변환하는 것이다.

CNN 블록의 입력은 일반적으로 공간 차원(Spatial Dimension)과 특징 채널(Feature Channel)을 포함하는 다차원 텐서(Multidimensional Tensor)로 표현된다. 2차원 이미지 배치(Batch)의 경우, 이러한 텐서는 딥러닝 프레임워크(Deep Learning Framework)에 따라 일반적으로 NCHW 또는 NHWC 형식을 따른다. 공간 차원은 각 특징 맵(Feature Map)의 높이(Height)와 너비(Width)를 나타내며, 채널 차원(Channel Dimension)은 서로 다른 유형의 시각 정보 또는 학습된 정보를 표현한다.

합성곱 계층은 CNN 블록 내부에서 핵심적인 특징 추출(Feature Extraction) 연산을 수행한다. 학습 가능한 필터(Trainable Filter)의 집합은 입력 텐서(Input Tensor)의 국소 영역(Local Region)을 이동하면서 인접한 값들의 가중 결합(Weighted Combination)을 계산한다. 각 필터는 특정 공간 패턴(Spatial Pattern)에 반응하는 출력 특징 맵(Output Feature Map)을 생성한다. 학습 과정에서 이러한 필터는 신경망의 최적화 목적(Optimization Objective)에 기여하는 특징에 점진적으로 민감하게 반응하도록 발전한다.

전통적인 수작업 특징 추출 방법(Handcrafted Feature Extraction Method)과 달리, 합성곱 필터(Convolutional Filter)는 학습을 통해 자동으로 최적화된다. 초기 CNN 블록은 일반적으로 경계선(Edge), 색상 변화(Color Transition), 방향성 기울기(Directional Gradient), 기본적인 질감(Texture)에 민감하게 반응하도록 학습된다. 더 깊은 블록은 이러한 저수준 반응(Low-Level Response)을 더욱 복잡한 구조로 결합하여 객체 구성 요소(Object Component), 기하학적 배열(Geometric Arrangement), 작업 특화 의미 정보(Task-Specific Semantic Information)를 표현할 수 있도록 한다.

커널 크기(Kernel Size)는 각 합성곱 연산의 공간적 범위(Spatial Extent)를 결정하는 중요한 구조적 매개변수(Structural Parameter)이다. 일반적인 CNN 블록은 비교적 적절한 계산 요구량(Computational Requirement)으로 효과적인 국소 특징 추출(Local Feature Extraction)을 수행할 수 있는 3×3 커널을 사용한다. 더 큰 커널은 넓은 공간적 관계를 직접 포착할 수 있으며, 작은 커널을 연속적으로 적용하면 여러 변환과 중간 비선형성(Intermediate Nonlinearity)을 통해 수용 영역(Receptive Field)을 확장할 수 있다.

스트라이드(Stride)와 패딩(Padding)은 합성곱 연산이 특징 맵의 공간 차원에 미치는 영향을 결정한다. 스트라이드가 1이면 필터는 인접한 공간 위치(Spatial Position)를 순차적으로 탐색하며, 더 큰 스트라이드는 출력 해상도(Output Resolution)를 감소시킨다. 패딩은 특징 맵의 경계 주변에 추가적인 값을 삽입하여 출력 차원(Output Dimension)을 제어하고 경계 정보(Boundary Information)를 보존한다. 이러한 매개변수는 연속적인 CNN 블록 사이에서 공간 정보가 전달되는 방식을 결정한다.

합성곱 필터의 개수는 블록에서 생성되는 출력 채널(Output Channel)의 개수를 결정한다. 채널 용량(Channel Capacity)을 증가시키면 신경망은 더욱 다양한 학습 특징(Learned Feature)을 표현할 수 있지만, 매개변수 개수(Parameter Count), 메모리 사용량(Memory Consumption), 계산 요구량도 함께 증가한다. 따라서 효과적인 CNN 아키텍처는 대상 작업(Target Task)의 복잡도와 가용 컴퓨팅 자원(Computing Resource)에 따라 공간 해상도(Spatial Resolution)와 채널 용량 사이의 균형을 유지한다.

매개변수 공유(Parameter Sharing)는 CNN 블록 구조를 정의하는 핵심적인 특성이다. 합성곱 필터는 서로 다른 공간 위치에 동일한 학습 가능 가중치(Trainable Weight)를 적용하여 이미지 전체에서 유사한 패턴을 인식할 수 있도록 한다. 이러한 매개변수 공유는 국소 연결성(Local Connectivity)과 결합되어 동일한 공간 입력(Spatial Input)을 처리하는 완전 연결 변환(Fully Connected Transformation)과 비교했을 때 학습 가능한 매개변수의 개수를 크게 감소시킨다.

합성곱 연산 이후에는 활성화 함수가 연산 구조에 비선형성(Nonlinearity)을 도입한다. 비선형 활성화 함수(Nonlinear Activation Function)가 없다면 일반적인 조건에서 연속적인 합성곱 계층은 전체적으로 하나의 아핀 변환(Affine Transformation)에 머무르게 되어 표현 능력(Representational Capacity)이 제한된다. 비선형 변환(Nonlinear Transformation)은 CNN 블록이 시각 특징 사이의 복잡한 관계를 학습하고 선형 연산(Linear Operation)만으로는 표현할 수 없는 결정 경계(Decision Boundary)를 구성할 수 있도록 한다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 전통적인 CNN 블록에서 가장 널리 사용되는 활성화 함수 중 하나이다. ReLU는 음수 입력값(Negative Input Value)을 억제하면서 양수 반응(Positive Response)을 보존하여 계산 효율적인 비선형 변환을 제공한다. 대안적인 활성화 함수인 Leaky ReLU, 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 가중 선형 유닛(Sigmoid Linear Unit, SiLU)은 서로 다른 반응 특성(Response Characteristic)을 제공하며, 특정 아키텍처에서 최적화 성능 또는 표현 품질(Representation Quality)을 향상할 수 있다.

정규화 계층은 합성곱 연산과 활성화 연산 사이에 자주 배치된다. 배치 정규화(Batch Normalization)는 학습 과정에서 계산된 통계량(Statistics)을 사용하여 채널별 활성화 값(Channel-Wise Activation)을 표준화하고 학습 가능한 스케일링(Scaling) 및 이동(Shifting) 매개변수를 적용한다. 이러한 연산은 수치적 안정성(Numerical Stability)을 향상하고 더욱 효과적인 기울기 전파(Gradient Propagation)를 지원하며, 심층 CNN 아키텍처의 최적화 과정에서 특정 매개변수 초기화(Parameter Initialization) 방식에 대한 민감도를 감소시킬 수 있다.

합성곱, 정규화, 활성화 연산의 배치 순서(Ordering)는 CNN 블록의 동작 특성에 영향을 미친다. 일반적인 구조에서는 합성곱을 먼저 적용한 후 정규화와 비선형 활성화를 수행한다. 그러나 사전 활성화 아키텍처(Pre-Activation Architecture)는 정규화와 활성화를 합성곱 이전에 배치한다. 이러한 대안적인 연산 배치는 블록 구조가 정보 전파(Information Propagation), 최적화 동역학(Optimization Dynamics), 전체 신경망 성능(Network Performance)에 영향을 미치는 설계 선택(Design Choice)임을 보여준다.

풀링 연산은 특징 맵의 공간 해상도를 감소시키는 메커니즘(Mechanism)을 제공한다. 최대 풀링(Max Pooling)은 국소 영역에서 가장 강한 활성화 값을 선택하는 반면, 평균 풀링(Average Pooling)은 평균 반응(Mean Response)을 계산한다. 두 연산 모두 후속 계층(Subsequent Layer)에서 처리해야 하는 공간 정보의 양을 감소시키므로 계산 효율성(Computational Efficiency)을 향상할 수 있지만, 특징 보존(Feature Preservation)과 공간 정밀도(Spatial Precision) 사이에서 서로 다른 절충 관계(Trade-Off)를 발생시킨다.

풀링은 입력 패턴의 작은 공간적 이동(Spatial Translation)과 국소적 변화(Local Variation)에 대해 제한적인 강건성(Robustness)을 제공할 수 있다. 그러나 과도한 풀링은 객체 위치 추정(Object Localization), 의미론적 분할(Semantic Segmentation), 산업용 결함 검사(Industrial Defect Inspection)에 필수적인 세밀한 정보(Fine-Grained Information)를 제거할 수 있다. 따라서 현대적인 CNN 아키텍처는 모든 블록에 풀링 연산을 삽입하는 대신 스트라이드 합성곱(Strided Convolution)을 포함한 정교하게 제어된 다운샘플링 전략(Downsampling Strategy)을 사용하는 경우가 많다.

CNN 블록의 순차적 배치(Sequential Arrangement)는 계층적 특징 추출 아키텍처(Hierarchical Feature Extraction Architecture)를 형성한다. 초기 블록은 일반적으로 고해상도 특징 맵(High-Resolution Feature Map)을 처리하면서 기본적인 시각 패턴(Visual Pattern)을 포착한다. 중간 블록은 이러한 패턴을 질감, 윤곽선(Contour), 구조적 구성 요소(Structural Component)로 결합한다. 후기 블록은 대상 응용 분야(Target Application)와 관련된 더욱 넓은 문맥적 관계(Contextual Relationship)와 의미적 특성(Semantic Characteristic)을 인코딩하는 추상적인 표현(Abstract Representation)을 처리한다.

수용 영역(Receptive Field)은 특정 특징 활성화(Feature Activation)에 영향을 미칠 수 있는 원본 입력(Original Input)의 영역을 의미한다. 연속적인 블록을 거치면서 합성곱과 다운샘플링 연산이 누적됨에 따라 이론적 수용 영역(Theoretical Receptive Field)은 일반적으로 확장된다. 이러한 확장은 더 깊은 CNN 블록이 더욱 넓은 공간 영역으로부터 정보를 통합할 수 있도록 한다. 다만 수용 영역 내부에서 개별 입력 위치(Input Position)가 실제로 기여하는 정도는 상당히 다를 수 있다.

CNN 아키텍처는 여러 블록을 유사한 공간 해상도와 채널 구성(Channel Configuration)을 공유하는 스테이지(Stage)로 조직하는 경우가 많다. 스테이지 사이의 전환(Stage Transition)은 일반적으로 공간 차원을 감소시키는 동시에 특징 채널의 개수를 증가시킨다. 이러한 점진적 변환(Progressive Transformation)은 고해상도 공간 정보를 처리하는 비용을 제어하면서 더욱 풍부한 의미적 표현(Semantic Representation)을 학습하는 데 계산 자원(Computational Resource)을 할당할 수 있도록 한다.

CNN 블록의 계산 비용(Computational Cost)은 커널 차원(Kernel Dimension), 입력 채널(Input Channel), 출력 채널, 출력 공간 해상도에 따라 결정된다. 표준 합성곱(Standard Convolution)의 경우 곱셈-누산 연산(Multiply-Accumulate Operation, MAC)의 개수는 이러한 요소들의 곱에 비례하여 증가한다. 따라서 초기 고해상도 블록은 더 깊은 계층과 비교하여 상대적으로 적은 매개변수를 가지고 있더라도 상당한 계산 요구량을 발생시킬 수 있다.

현대적인 CNN 아키텍처는 계산 효율성과 학습 효과(Training Effectiveness)를 향상하기 위해 다양한 구조적 변형(Structural Variation)을 도입한다. 병목 블록(Bottleneck Block)은 공간 합성곱 연산 전후에 점별 합성곱(Pointwise Convolution)을 사용하여 채널 차원을 축소하거나 확장한다. 깊이별 분리 합성곱 블록(Depthwise Separable Convolution Block)은 공간 정보와 채널 간 상호작용(Channel Interaction)을 분리하여 처리함으로써 일반적으로 사용되는 여러 구성에서 표준 합성곱보다 계산 요구량을 감소시킨다.

잔차 연결(Residual Connection)은 전통적인 CNN 블록 구조를 확장하는 또 다른 중요한 방법이다. 잔차 블록(Residual Block)은 순차적인 변환에만 의존하는 대신 원본 입력과 변환된 특징(Transformed Feature)을 결합하는 지름길 경로(Shortcut Pathway)를 도입한다. 이러한 경로는 결합되는 표현의 차원이 서로 호환되거나 투영 연산(Projection Operation)을 통해 적절하게 조정되는 경우, 심층 신경망(Deep Neural Network) 전체에서 정보와 기울기가 더욱 원활하게 전파되도록 지원한다.

CNN 블록의 순전파(Forward Pass)는 현재 학습 가능한 매개변수의 값에 따라 입력 텐서를 변환한다. 합성곱은 중간 특징 맵(Intermediate Feature Map)을 생성하고, 정규화는 특징 맵의 통계적 특성(Statistical Property)을 조정하며, 활성화는 비선형성을 도입한다. 선택적인 다운샘플링(Optional Downsampling)은 공간 해상도를 변경한다. 이렇게 생성된 출력 텐서(Output Tensor)는 더 큰 신경망 내부에서 다음 블록 또는 작업 특화 예측 구성 요소(Task-Specific Prediction Component)의 입력으로 사용된다.

역전파(Backpropagation) 과정에서 기울기(Gradient)는 각 CNN 블록의 연산을 역순으로 통과한다. 이러한 기울기는 목적 함수(Objective Function)를 감소시키기 위해 합성곱 가중치(Convolutional Weight)와 기타 학습 가능한 매개변수를 어떻게 조정해야 하는지를 결정한다. 따라서 블록 구조는 순방향 특징 추출(Forward Feature Extraction)뿐만 아니라 전체 신경망 아키텍처에서 이루어지는 기울기 기반 학습(Gradient-Based Learning)의 안정성과 효과에도 영향을 미친다.

최종 CNN 블록은 예측 헤드(Prediction Head)의 요구사항과 호환되는 표현을 생성해야 한다. 이미지 분류 아키텍처(Image Classification Architecture)는 공간 특징 맵을 압축된 채널별 표현(Compact Channel-Wise Representation)으로 변환하기 위해 전역 평균 풀링(Global Average Pooling, GAP)을 자주 사용한다. 객체 검출(Object Detection)과 분할(Segmentation) 아키텍처는 일반적으로 공간적으로 구성된 특징을 유지하며, 서로 다른 공간 스케일(Spatial Scale)에서의 예측을 지원하기 위해 여러 스테이지의 출력을 결합하는 경우가 많다.

CNN 블록의 출력을 분석하는 것은 합성곱 아키텍처(Convolutional Architecture)의 내부 동작(Internal Behavior)을 이해하는 데 중요한 통찰력을 제공한다. 필터 시각화(Filter Visualization), 특징 맵 검사(Feature Map Inspection), 활성화 통계(Activation Statistics), 기울기 분석(Gradient Analysis)은 개별 블록이 입력 패턴에 어떻게 반응하는지를 보여줄 수 있다. 이러한 관찰은 비활성 채널(Inactive Channel), 과도한 정보 손실(Information Loss), 불안정한 활성화 분포(Activation Distribution), 그리고 모델의 효과를 감소시킬 수 있는 기타 구조적 문제(Structural Problem)를 식별하는 데 도움이 된다.

궁극적으로 CNN 블록 구조는 국소 특징 추출(Local Feature Extraction), 비선형 표현 학습(Nonlinear Representation Learning), 공간 정보 보존(Spatial Information Preservation), 계산 효율성(Computational Efficiency) 사이의 근본적인 관계를 확립한다. 이러한 연산들이 서로 어떻게 상호작용하는지를 이해하는 것은 고전적 CNN 아키텍처(Classical CNN Architecture), 현대적 합성곱 백본(Modern Convolutional Backbone), 학습 전략(Training Strategy), 그리고 다양한 응용 분야에서 활용되는 실용적인 컴퓨터 비전 시스템(Practical Computer Vision System)을 학습하기 위한 기반이 된다.

## 04.01 Conv Activation Pooling Block [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱--활성화--풀링 블록(Convolution--Activation--Pooling Block)은 합성곱 신경망(Convolutional Neural Network, CNN)의 기본적인 연산 구조(Computational Structure)이다. 이 블록은 국소 특징 추출(Local Feature Extraction), 비선형 변환(Nonlinear Transformation), 공간 차원 축소(Spatial Dimensionality Reduction)를 수행하는 세 가지 상호 보완적인 연산을 결합한다. 이러한 연산을 반복적으로 적용함으로써 CNN은 원시 이미지 데이터(Raw Image Data)를 시각 인식(Visual Recognition)과 예측(Prediction)에 적합한 구조화된 특징 표현(Structured Feature Representation)으로 점진적으로 변환한다.

합성곱 연산(Convolution Operation)은 블록 내부에서 핵심적인 특징 추출 메커니즘(Feature Extraction Mechanism)의 역할을 수행한다. 합성곱 계층(Convolutional Layer)은 입력 텐서(Input Tensor)의 국소 영역(Local Region)에 학습 가능한 필터(Trainable Filter)의 집합을 적용하여 인접한 픽셀(Pixel) 또는 특징 값(Feature Value)의 가중 결합(Weighted Combination)을 계산한다. 각 필터는 입력 전체의 서로 다른 위치에서 특정 공간 패턴(Spatial Pattern)에 대한 반응을 나타내는 특징 맵(Feature Map)을 생성한다.

입력 이미지(Input Image)는 일반적으로 높이(Height), 너비(Width), 채널(Channel) 차원을 포함하는 다차원 텐서(Multidimensional Tensor)로 표현된다. 예를 들어, 224 × 224 해상도를 가진 RGB 이미지는 빨간색(Red), 초록색(Green), 파란색(Blue) 정보에 해당하는 세 개의 입력 채널(Input Channel)을 포함한다. 32개의 필터를 포함하는 합성곱 계층을 적용하면 32개의 출력 특징 맵(Output Feature Map)이 생성되며, 각각은 원본 이미지(Original Image)에 대한 서로 다른 학습된 변환(Learned Transformation)을 표현한다.

합성곱 출력(Convolutional Output)의 공간 차원(Spatial Dimension)은 커널 크기(Kernel Size), 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation)에 따라 결정된다. 팽창률이 1인 경우, 스트라이드 1과 패딩 1을 사용하는 3×3 합성곱은 공간 해상도(Spatial Resolution)를 유지한다. 이러한 구성은 이미지 해상도(Image Resolution)를 즉시 감소시키지 않으면서 국소 공간 특징(Local Spatial Feature)을 추출할 수 있도록 하므로 시각 특징 학습(Visual Feature Learning)의 초기 단계에서 특히 유용하다.

표준 합성곱(Standard Convolution)의 각 합성곱 필터(Convolutional Filter)는 모든 입력 채널에 걸쳐 확장되며, 각 채널의 정보를 하나의 출력 특징 맵으로 결합한다. 예를 들어, 세 개의 입력 채널과 32개의 출력 채널(Output Channel)을 가지며 3×3 커널을 사용하는 합성곱 계층은 864개의 학습 가능한 커널 가중치(Trainable Kernel Weight)를 포함한다. 각 출력 채널에 별도의 편향(Bias)이 포함되면 전체 학습 가능한 매개변수(Trainable Parameter)의 개수는 896개가 된다.

매개변수 공유(Parameter Sharing)는 합성곱 필터가 서로 다른 공간 위치(Spatial Position)에 동일한 가중치(Weight)를 적용할 수 있도록 한다. 이러한 메커니즘은 경계 효과(Boundary Effect)와 샘플링 효과(Sampling Effect)의 영향을 받지만, 입력 이미지 내의 위치와 관계없이 유사한 패턴을 인식할 수 있도록 한다. 완전 연결 계층(Fully Connected Layer)과 비교했을 때 합성곱 계층은 공간적 국소성(Spatial Locality)을 활용하여 이미지 처리(Image Processing)에 필요한 매개변수의 개수를 크게 감소시킨다.

합성곱 계층의 출력은 양수(Positive Value), 음수(Negative Value), 그리고 0에 가까운 값(Near-Zero Value)을 포함할 수 있는 수치적 반응(Numerical Response)으로 구성된다. 이러한 반응은 학습된 필터(Learned Filter)와 국소 입력 패턴(Local Input Pattern) 사이의 일치 정도와 방향을 나타낸다. 그러나 합성곱 연산만으로는 충분한 비선형 표현 능력(Nonlinear Representational Capacity)을 제공할 수 없다. 비선형 변환 없이 연속적으로 수행되는 합성곱 연산은 아핀 연산(Affine Operation)에 머무르기 때문이다.

활성화 함수(Activation Function)는 전통적인 CNN 블록에서 합성곱 연산 직후에 비선형성(Nonlinearity)을 도입한다. 이러한 변환은 신경망이 시각 특징(Visual Feature)의 복잡한 조합을 구별하고 선형 필터링(Linear Filtering)만으로는 얻을 수 없는 표현을 구성할 수 있도록 한다. 따라서 비선형 활성화(Nonlinear Activation)는 여러 합성곱 계층에 걸쳐 계층적 특징 표현(Hierarchical Feature Representation)을 발전시키는 데 필수적인 요소이다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 구조적 단순성과 계산 효율성(Computational Efficiency)으로 인해 일반적으로 사용된다. ReLU는 음수 활성화 값(Negative Activation Value)을 0으로 대체하면서 양수 값(Positive Value)은 변경하지 않고 유지한다. 이러한 동작은 선택적으로 활성화된 특징 맵(Selectively Activated Feature Map)을 생성하고 양수 반응을 통해 효과적인 기울기 전파(Gradient Propagation)를 지원한다. 그러나 음수 영역에 지속적으로 머무르는 뉴런(Neuron)은 활성화 함수를 통해 기울기(Gradient)를 전달받지 못할 수 있다.

대안적인 활성화 함수(Alternative Activation Function)는 비선형 특징 변환(Nonlinear Feature Transformation)에 대해 서로 다른 접근 방식을 제공한다. 누설 정류 선형 유닛(Leaky ReLU)은 음수 입력에 대해 0이 아닌 작은 기울기를 유지하는 반면, 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)과 시그모이드 가중 선형 유닛(Sigmoid Linear Unit, SiLU)은 더욱 부드러운 변환(Smooth Transformation)을 적용한다. 활성화 함수의 선택은 활성화 분포(Activation Distribution), 기울기 동작(Gradient Behavior), 계산 요구량(Computational Requirement), 합성곱 아키텍처(Convolutional Architecture)의 전반적인 최적화 특성(Optimization Characteristic)에 영향을 미친다.

합성곱과 활성화 연산 이후에는 생성된 특징 맵의 공간 차원을 감소시키기 위해 풀링(Pooling)이 자주 적용된다. 풀링은 국소 이웃 영역(Local Neighborhood) 내부의 반응을 요약하여 후속 계층(Subsequent Layer)이 더욱 작은 표현을 처리할 수 있도록 한다. 표준 합성곱 계층과 달리 전통적인 최대 풀링(Max Pooling)과 평균 풀링(Average Pooling)은 학습 가능한 필터 가중치를 도입하지 않으므로 비교적 단순한 공간 집계 연산(Spatial Aggregation Operation)에 해당한다.

최대 풀링(Max Pooling)은 각 풀링 윈도우(Pooling Window) 내부에서 가장 큰 활성화 값을 선택한다. 패딩 없이 스트라이드 2를 사용하는 2×2 최대 풀링 연산을 적용하면 짝수 공간 차원을 가진 특징 맵의 높이와 너비는 각각 원래 크기의 절반으로 감소한다. 이러한 연산은 상대적으로 약한 활성화 값(Weak Activation)을 제거하면서 가장 강한 국소 반응(Local Response)을 보존하여 이전 합성곱 계층에서 검출된 두드러진 특징(Prominent Feature)을 강조한다.

평균 풀링(Average Pooling)은 각 국소 윈도우(Local Window) 내부에 포함된 활성화 값의 산술 평균(Arithmetic Mean)을 계산한다. 평균 풀링은 가장 강한 반응만을 유지하는 대신 해당 영역의 전체적인 활성화 강도(Activation Intensity)를 요약한다. 이러한 동작은 개별적인 최댓값(Isolated Peak)보다 분산된 특징 정보(Distributed Feature Information)가 중요한 경우에 유용할 수 있다. 그러나 평균화(Averaging)는 세밀한 시각 정보(Fine Visual Detail)와 관련된 작지만 중요한 반응을 약화시킬 수 있다.

전체 변환 과정(Complete Transformation)은 수치적인 텐서 예제(Numerical Tensor Example)를 통해 설명할 수 있다. 224 × 224 크기의 RGB 이미지 16개를 포함하는 입력 텐서는 스트라이드 1과 패딩 1을 적용하는 32개의 3×3 필터로 구성된 합성곱 계층을 통해 처리된다. ReLU는 생성된 텐서 차원(Tensor Dimension)을 그대로 유지하며, 스트라이드 2를 사용하는 2×2 풀링은 각 이미지에 대해 112 × 112 크기의 특징 맵 32개를 생성한다.

공간 차원의 감소는 후속 합성곱 계층의 계산 요구량에 직접적인 영향을 미친다. 높이와 너비를 각각 절반으로 감소시키면 공간 위치의 개수(Number of Spatial Positions)는 원래 값의 4분의 1로 감소한다. 다른 합성곱 매개변수(Convolutional Parameter)가 동일하게 유지되는 경우, 이러한 감소는 곱셈-누산 연산(Multiply-Accumulate Operation, MAC)의 개수와 중간 특징 활성화 값(Intermediate Feature Activation)을 저장하는 데 필요한 메모리(Memory)를 크게 감소시킨다.

풀링은 학습된 표현(Learned Representation)의 공간적 민감도(Spatial Sensitivity)에도 영향을 미친다. 최대 풀링은 가장 강한 반응이 동일한 풀링 영역(Pooling Region) 내부에 유지되는 경우 특징 위치(Feature Position)의 작은 변화에 대해 제한적인 강건성(Robustness)을 제공할 수 있다. 그러나 풀링은 완전한 이동 불변성(Translation Invariance)을 보장하지 않는다. 입력 위치(Input Position)의 변화가 특징과 풀링 윈도우 사이의 정렬(Alignment)을 변경하여 서로 다른 출력 표현(Output Representation)을 생성할 수 있기 때문이다.

합성곱, 활성화, 풀링 블록을 반복적으로 적용하면 더 깊은 특징 표현의 수용 영역(Receptive Field)이 점진적으로 확장된다. 예를 들어, 3×3 합성곱 이후에 2×2 풀링을 적용하면 각각의 풀링 출력(Pooled Output)에 대해 원본 입력의 4×4 위치에 해당하는 이론적 수용 영역(Theoretical Receptive Field)이 형성된다. 후속 블록은 점차 넓은 영역에서 정보를 통합함으로써 더욱 복잡한 공간적 관계(Spatial Relationship)를 표현할 수 있도록 한다.

현대적인 CNN 구현(Modern CNN Implementation)은 합성곱과 활성화 사이에 정규화(Normalization)를 자주 도입한다. 배치 정규화(Batch Normalization)는 채널별 반응(Channel-Wise Response)을 표준화하고 학습 가능한 스케일링(Scaling) 및 이동(Shifting) 매개변수를 적용하기 위해 일반적으로 사용된다. 이렇게 구성된 합성곱--정규화--활성화--풀링 구조(Convolution--Normalization--Activation--Pooling Structure)는 특징 추출, 비선형 변환, 공간 축소라는 기본적인 역할을 유지하면서 전통적인 CNN 블록을 확장한다.

이 블록의 순전파(Forward Pass)는 명확하게 정의된 연산 순서(Computational Sequence)를 따른다. 합성곱은 특징 반응(Feature Response)을 생성하고, 활성화는 이러한 반응을 비선형적으로 변환하며, 풀링은 인접한 활성화 값을 집계한다. 역전파(Backpropagation) 과정에서는 기울기가 이러한 연산을 역순으로 통과한다. 최대 풀링은 일반적으로 선택된 최댓값 위치(Maximum Position)로 기울기를 전달하는 반면, 평균 풀링은 해당 입력 영역(Input Region) 전체에 기울기를 분배한다.

딥러닝 프레임워크(Deep Learning Framework)에서의 실용적인 구현(Practical Implementation)은 일반적으로 합성곱 계층, 활성화 계층(Activation Layer), 풀링 계층(Pooling Layer)을 재사용 가능한 모듈(Reusable Module)로 결합하는 방식으로 이루어진다. 여러 블록을 연결하기 위해서는 일관된 텐서 차원, 적절한 패딩, 호환 가능한 채널 구성(Channel Configuration)이 필수적이다. 개발 과정에서 중간 텐서 형상(Intermediate Tensor Shape)을 검사하면 구성 오류(Configuration Error)를 식별하고 의도하지 않은 공간 해상도의 감소를 방지할 수 있다.

전통적인 합성곱--활성화--풀링 블록은 유용한 기초 구조를 제공하지만, 모든 합성곱 아키텍처에서 풀링이 필수적인 것은 아니다. 과도한 공간 축소(Spatial Reduction)는 작은 객체 검출(Small Object Detection), 미세 결함 식별(Subtle Defect Identification), 정밀한 분할 경계(Segmentation Boundary) 생성에 필요한 정보를 제거할 수 있다. 따라서 현대적인 아키텍처는 풀링을 스트라이드 합성곱(Strided Convolution)으로 대체하거나 선택된 신경망 스테이지(Network Stage)에서 고해상도 특징 맵(High-Resolution Feature Map)을 유지할 수 있다.

궁극적으로 합성곱--활성화--풀링 블록은 학습 가능한 공간 필터링(Trainable Spatial Filtering), 비선형 표현 학습(Nonlinear Representation Learning), 차원 축소(Dimensionality Reduction)가 CNN 내부에서 어떻게 상호 협력하는지를 보여준다. 개별 연산과 이러한 연산의 결합 효과(Combined Effect)를 이해하는 것은 합성곱 신경망의 구현, 순전파와 역전파(Forward and Backward Propagation)의 분석, 그리고 다양한 컴퓨터 비전 작업(Computer Vision Task)에 적합한 아키텍처를 설계하기 위한 실용적인 기반을 확립한다.

## 04.02 Fully Connected vs Convolutional Layers

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

완전 연결 계층(Fully Connected Layer)과 합성곱 계층(Convolutional Layer)은 신경망(Neural Network) 내부에서 정보를 변환하는 두 가지 기본적인 접근 방식이다. 두 계층 모두 출력 표현(Output Representation)을 생성하기 위해 학습 가능한 가중치(Trainable Weight)와 편향(Bias)을 사용하지만, 연결성(Connectivity), 매개변수 구성(Parameter Organization), 공간 정보 처리(Spatial Information Processing), 계산 효율성(Computational Efficiency) 측면에서 상당한 차이를 보인다. 이러한 차이는 합성곱 계층이 컴퓨터 비전 작업(Computer Vision Task)에 특히 효과적인 이유를 설명한다.

밀집 계층(Dense Layer)이라고도 불리는 완전 연결 계층은 모든 입력 요소(Input Element)와 모든 출력 뉴런(Output Neuron) 사이에 직접적인 연결을 형성한다. 각 출력 뉴런은 모든 입력값(Input Value)의 가중합(Weighted Sum)을 계산하고 학습 가능한 편향(Trainable Bias)을 추가한다. 이러한 연산은 입력 특징(Input Feature) 사이의 제한 없는 상호작용(Interaction)을 가능하게 하며, 명시적인 공간 제약(Spatial Constraint)을 부과하지 않고 전체 입력 표현(Input Representation)에 걸쳐 정보를 통합할 수 있도록 한다.

합성곱 계층은 국소 수용 영역(Local Receptive Field)을 기반으로 하는 서로 다른 연결 구조(Connectivity Structure)를 채택한다. 모든 출력 요소(Output Element)를 전체 입력에 연결하는 대신, 합성곱 필터(Convolutional Filter)는 인접한 공간 영역(Spatial Region)을 처리하고 서로 다른 위치에 동일한 가중치를 적용한다. 이러한 구성은 의미 있는 시각 패턴(Visual Pattern)이 인접한 픽셀(Pixel) 또는 특징 요소(Feature Element) 사이의 관계에서 자주 나타난다는 관찰을 활용한다.

이러한 차이는 다차원 이미지 텐서(Multidimensional Image Tensor)를 처리할 때 특히 중요해진다. 완전 연결 계층은 일반적으로 전역 밀집 변환(Global Dense Transformation)을 수행하기 전에 공간 차원(Spatial Dimension)을 1차원 특징 벡터(One-Dimensional Feature Vector)로 평탄화(Flattening)해야 한다. 평탄화는 개별 수치 값(Numerical Value)과 그 순서를 유지하지만, 합성곱 연산(Convolution Operation)이 직접적으로 활용하는 명시적인 공간 구조(Spatial Organization)를 제거한다.

합성곱 계층은 입력 표현 내부의 위치에 대응하는 차원을 가진 특징 맵(Feature Map)을 생성함으로써 공간 구조를 보존한다. 각 출력 활성화 값(Output Activation)은 특정 공간 영역과 관련된 학습된 반응(Learned Response)을 나타낸다. 이러한 특성은 후속 합성곱 계층(Subsequent Convolutional Layer)이 인접한 반응을 결합하고 점차 복잡해지는 시각 구조(Visual Structure)의 표현을 구성할 수 있도록 한다.

매개변수 요구량(Parameter Requirement)의 차이는 224 × 224 × 3 크기의 RGB 이미지를 사용하여 설명할 수 있다. 이 이미지를 평탄화하면 150,528개의 요소를 포함하는 입력 벡터(Input Vector)가 생성된다. 1,024개의 출력 뉴런을 가진 완전 연결 계층은 154,140,672개의 학습 가능한 가중치와 1,024개의 편향을 필요로 한다. 이는 고해상도 이미지(High-Resolution Image)에 밀집 연결(Dense Connectivity)을 직접 적용할 경우 모델 크기(Model Size)가 얼마나 빠르게 증가하는지를 보여준다.

반면, 동일한 RGB 이미지에 대해 64개의 3×3 필터를 사용하는 표준 합성곱 계층(Standard Convolutional Layer)은 1,728개의 학습 가능한 커널 가중치(Trainable Kernel Weight)와 64개의 편향만을 필요로 한다. 합성곱 매개변수(Convolutional Parameter)의 개수는 입력의 공간 해상도(Spatial Resolution)가 아니라 커널 차원(Kernel Dimension)과 채널 개수(Channel Count)에 의해 결정된다. 그러나 필터는 여전히 여러 공간 위치에서 계산되어야 하므로 상당한 계산 작업량(Computational Workload)이 발생할 수 있다.

이러한 수치적 예제(Numerical Example)는 표현 능력(Representational Capacity)의 동등한 비교가 아니라 매개변수 확장 특성(Parameter Scaling)의 구조적 차이를 보여준다. 완전 연결 계층은 1,024개의 값을 포함하는 벡터를 생성하는 반면, 합성곱 계층은 64개의 공간 특징 맵(Spatial Feature Map)을 생성할 수 있다. 두 계층의 출력은 서로 다른 아키텍처 목적(Architectural Purpose)을 수행하므로 매개변수 개수(Parameter Count)만으로 특정 응용 분야에 어떤 변환이 더 적합한지를 결정할 수 없다.

매개변수 공유(Parameter Sharing)는 합성곱 계층과 완전 연결 계층을 구분하는 가장 중요한 특성 중 하나이다. 밀집 변환(Dense Transformation)에서는 일반적으로 각 연결이 독립적인 학습 가능 가중치(Independent Trainable Weight)를 가진다. 합성곱에서는 하나의 필터가 적용 가능한 모든 공간 위치에서 동일한 가중치를 사용하므로 학습된 패턴 검출기(Learned Pattern Detector)가 이미지 전체의 서로 다른 위치에 나타나는 유사한 구조에 반응할 수 있다.

이러한 공유 연결성(Shared Connectivity)은 시각 학습(Visual Learning)에 특히 적합한 아키텍처적 귀납 편향(Architectural Inductive Bias)을 도입한다. 신경망은 유용한 국소 패턴(Local Pattern)이 서로 다른 위치에서 나타날 수 있으며, 인접한 입력 요소들이 의미 있는 관계를 가지는 경우가 많다고 가정한다. 완전 연결 계층은 이러한 가정을 직접적으로 부과하지 않으므로 더 높은 유연성(Flexibility)을 제공하지만, 유사한 공간적 규칙성(Spatial Regularity)을 학습하기 위해 일반적으로 더 많은 매개변수와 학습 데이터(Training Data)를 필요로 한다.

합성곱 계층은 적절한 조건에서 이동 등변성(Translation Equivariance)을 나타낸다. 입력 패턴(Input Pattern)이 공간적으로 이동하면 해당 특징 반응(Feature Response)도 이에 대응하는 방식으로 이동한다. 스트라이드(Stride)가 1인 표준 합성곱은 경계 효과(Boundary Effect)가 발생하는 영역을 제외하면 이러한 특성을 지원한다. 반면, 패딩(Padding), 스트라이드 연산(Strided Operation), 풀링(Pooling)은 이러한 특성에 제한을 발생시킬 수 있다. 완전 연결 계층은 본질적으로 이와 동등한 공간적 동작(Spatial Behavior)을 제공하지 않는다.

이동 등변성은 이동 불변성(Translation Invariance)과 구분되어야 한다. 등변성(Equivariance)은 입력 위치(Input Position)의 변화가 특징 위치(Feature Position)의 대응되는 변화를 발생시킨다는 의미이며, 불변성(Invariance)은 표현 또는 예측(Prediction)이 변경되지 않고 유지된다는 의미이다. CNN 아키텍처는 풀링, 전역 집계(Global Aggregation), 데이터 증강(Data Augmentation), 작업 특화 학습 목적(Task-Specific Training Objective)을 통해 제한적이거나 근사적인 이동 불변성(Approximate Translation Invariance)을 발전시킬 수 있다.

완전 연결 뉴런(Fully Connected Neuron)의 수용 영역(Receptive Field)은 일반적으로 전체 입력 벡터를 포함하므로 전역적으로 분산된 정보(Globally Distributed Information)를 직접 통합할 수 있다. 합성곱 출력(Convolutional Output)은 초기에는 커널 구성(Kernel Configuration)에 의해 결정되는 제한된 공간 이웃 영역(Spatial Neighborhood)에 의존한다. 여러 합성곱 계층을 적층(Stacking)하면 수용 영역이 점진적으로 확장되어 더 깊은 특징 표현이 더욱 넓은 문맥 정보(Contextual Information)를 포함할 수 있게 된다.

이러한 점진적인 확장은 계층적 특징 학습(Hierarchical Feature Learning)을 지원한다. 초기 합성곱 계층은 일반적으로 경계선(Edge), 기울기(Gradient), 색상 변화(Color Transition)와 같은 기본적인 패턴을 포착하며, 중간 계층(Intermediate Layer)은 이러한 반응을 질감(Texture)과 구조적 구성 요소(Structural Component)로 결합한다. 더 깊은 계층(Deeper Layer)은 점차 추상적인 관계(Abstract Relationship)를 인코딩할 수 있다. 완전 연결 계층도 복잡한 표현을 학습할 수 있지만, 연결 구조 자체가 공간적 계층 구조(Spatial Hierarchy)를 명시적으로 강제하지는 않는다.

계산 효율성(Computational Efficiency)은 매개변수 효율성(Parameter Efficiency)과 별도로 평가되어야 한다. 완전 연결 계층은 입력 및 출력 차원에 걸쳐 행렬 곱셈(Matrix Multiplication)을 수행하는 반면, 합성곱 계층은 여러 공간 위치에 필터를 반복적으로 적용한다. 따라서 합성곱 계층은 학습 가능한 매개변수의 개수가 상당히 적더라도 특정 밀집 계층보다 더 많은 산술 연산(Arithmetic Operation)을 필요로 할 수 있으며, 특히 고해상도 특징 맵(High-Resolution Feature Map)을 처리하는 경우 이러한 특성이 두드러진다.

메모리 사용량(Memory Consumption) 역시 두 계층 유형 사이에서 차이를 보인다. 대규모 완전 연결 계층은 가중치, 기울기, 최적화기 상태(Optimizer State)를 저장하기 위해 상당한 메모리를 필요로 할 수 있다. 합성곱 계층은 일반적으로 매개변수 관련 메모리 요구량(Parameter-Related Memory Requirement)을 감소시키지만, 대규모 중간 활성화 텐서(Intermediate Activation Tensor)를 생성할 수 있다. 학습 과정에서 이러한 활성화 값은 역전파(Backpropagation)를 위해 유지되거나 재계산되어야 하는 경우가 많으므로 전체 메모리 사용량(Memory Footprint)에 영향을 미친다.

두 계층 유형은 모두 기울기 기반 학습(Gradient-Based Learning)을 통해 최적화되지만, 기울기 누적 구조(Gradient Accumulation Structure)는 서로 다르다. 완전 연결 계층에서 각각의 독립적인 가중치는 해당 입력과 출력 사이의 연결에 관련된 기울기 기여분(Gradient Contribution)을 전달받는다. 합성곱 계층에서는 각각의 공유 커널 가중치(Shared Kernel Weight)에 대한 기울기가 해당 가중치가 연산에 참여하는 여러 공간 위치와 학습 샘플(Training Sample)로부터 발생하는 기여분을 누적한다.

매개변수 공유는 합성곱 필터가 관련된 패턴의 다양한 공간적 발생 사례(Spatial Occurrence)로부터 학습할 수 있도록 하므로 통계적 효율성(Statistical Efficiency)을 향상할 수 있다. 이러한 특성은 가능한 변환의 범위를 제한함으로써 이미지 기반 작업(Image-Based Task)에서 더 나은 일반화(Generalization)를 지원하는 경우가 많다. 그럼에도 불구하고 합성곱 신경망에서도 과적합(Overfitting)이 발생할 수 있으며, 완전 연결 계층 역시 모델 용량(Model Capacity), 학습 데이터, 규제(Regularization)가 적절하게 제어되면 효과적으로 일반화할 수 있다.

전통적인 CNN 아키텍처(Classical CNN Architecture)는 하나의 신경망 내부에서 합성곱 계층과 완전 연결 계층을 결합하는 경우가 많다. 합성곱 블록(Convolutional Block)은 공간적으로 구성된 특징(Spatially Organized Feature)을 추출하고, 완전 연결 계층은 이러한 표현을 작업 특화 예측(Task-Specific Prediction)으로 통합한다. LeNet, AlexNet, VGG와 같은 아키텍처는 이러한 일반적인 구성을 보여주지만, 구체적인 계층 구성(Layer Configuration)과 매개변수 분포(Parameter Distribution)는 상당히 다르다.

현대적인 분류 아키텍처(Modern Classification Architecture)는 대규모 완전 연결 구조(Fully Connected Structure)를 전역 평균 풀링(Global Average Pooling, GAP)과 소규모 분류 계층(Classification Layer)의 조합으로 대체하는 경우가 많다. 전역 평균 풀링은 각각의 특징 채널(Feature Channel)을 하나의 값으로 요약하여 밀집 예측(Dense Prediction)을 수행하기 전에 표현의 차원(Dimensionality)을 감소시킨다. 이러한 설계는 합성곱 백본(Convolutional Backbone)에서 추출된 유용한 의미 정보(Semantic Information)를 유지하면서 매개변수의 개수를 크게 감소시킬 수 있다.

1×1 합성곱(One-by-One Convolution)은 합성곱 변환과 완전 연결 변환(Fully Connected Transformation) 사이의 중요한 개념적 연결(Conceptual Connection)을 제공한다. 각 공간 위치에서 1×1 합성곱은 입력 채널(Input Channel)에 대한 학습된 선형 결합(Learned Linear Combination)을 수행하여 출력 채널(Output Channel)을 생성한다. 이러한 연산은 모든 공간 요소(Spatial Element)를 전역적으로 연결하는 대신 동일한 가중치를 여러 위치에서 공유하면서 각각의 공간 위치에 독립적으로 적용되는 밀집 변환과 유사하다.

완전 연결 계층은 입력이 압축된 특징 벡터(Compact Feature Vector)로 구성되거나 특징 사이의 제한 없는 상호작용이 필요한 경우 여전히 중요한 역할을 수행한다. 완전 연결 계층은 분류 헤드(Classification Head), 회귀 헤드(Regression Head), 임베딩 변환(Embedding Transformation), 다중 모달 특징 통합(Multimodal Feature Integration)에 일반적으로 사용된다. 합성곱 계층은 공간 구조, 국소 패턴, 반복적인 구조(Repeated Structure)가 학습 작업에 중요한 정보를 제공하는 경우 일반적으로 더욱 적합하다.

완전 연결 계층과 합성곱 계층 사이의 선택은 배포 요구사항(Deployment Requirement)에도 의존한다. 모델 크기, 활성화 메모리(Activation Memory), 추론 지연시간(Inference Latency), 하드웨어 가속(Hardware Acceleration), 입력 해상도(Input Resolution)를 종합적으로 평가해야 한다. 합성곱 계층은 현대적인 가속기(Modern Accelerator)에서 최적화된 구현(Optimized Implementation)의 이점을 얻을 수 있지만, 실제 성능은 텐서 차원(Tensor Dimension), 연산자 구성(Operator Configuration), 메모리 대역폭(Memory Bandwidth), 대상 하드웨어(Target Hardware)의 처리 능력에 따라 달라진다.

궁극적으로 완전 연결 계층과 합성곱 계층은 상호 배타적인 대안(Mutually Exclusive Alternative)이 아니라 상호 보완적인 연산 구조(Complementary Computational Structure)로 이해해야 한다. 합성곱 계층은 국소성(Locality)과 매개변수 공유를 통해 효율적인 공간 특징 추출(Spatial Feature Extraction)을 제공하는 반면, 완전 연결 계층은 학습된 표현(Learned Representation)의 유연한 통합을 가능하게 한다. 이러한 특성을 적절하게 결합하는 것은 이미지 분류(Classification), 객체 검출(Detection), 분할(Segmentation), 산업용 컴퓨터 비전 시스템(Industrial Computer Vision System)을 위한 효과적인 CNN 아키텍처를 설계하는 데 필수적이다.

## 04.03 Parameter Sharing and Locality

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

매개변수 공유(Parameter Sharing)와 국소성(Locality)은 합성곱 신경망(Convolutional Neural Network, CNN)을 전통적인 완전 연결 신경망(Fully Connected Neural Network)과 구분하는 두 가지 기본적인 아키텍처 원리(Architectural Principle)이다. 이러한 원리는 CNN이 인접한 입력 요소(Input Element) 사이의 의미 있는 관계를 유지하면서 공간적으로 구성된 정보(Spatially Organized Information)를 효율적으로 처리할 수 있도록 한다. 두 원리는 함께 시각 인식(Visual Recognition)과 공간 표현 학습(Spatial Representation Learning)에 특히 효과적인 귀납 편향(Inductive Bias)을 형성한다.

국소성(Locality)은 신경망의 연결성(Neural Connectivity)을 입력 표현(Input Representation) 내부의 제한된 이웃 영역(Neighborhood)으로 한정하는 것을 의미한다. 모든 출력 뉴런(Output Neuron)을 사용 가능한 전체 입력 요소에 연결하는 대신, 합성곱 계층(Convolutional Layer)은 상대적으로 작은 공간 영역(Spatial Region)을 처리한다. 이러한 구성은 자연 이미지(Natural Image)의 인접한 픽셀(Pixel)이 색상(Color), 밝기(Intensity), 질감(Texture), 경계선(Edge), 기하학적 구조(Geometric Structure)와 관련된 의미 있는 관계를 가지는 경우가 많다는 관찰을 반영한다.

특정 출력 활성화 값(Output Activation)에 영향을 미치는 국소 영역(Local Region)을 수용 영역(Receptive Field)이라고 한다. 표준 합성곱 계층(Standard Convolutional Layer)에서 초기 수용 영역은 주로 합성곱 커널(Convolutional Kernel)의 공간 차원(Spatial Dimension)과 팽창률(Dilation)에 의해 결정된다. 예를 들어, 팽창률이 1인 3×3 합성곱 커널은 개별 출력 활성화 값을 계산하기 위해 모든 입력 채널(Input Channel)에 걸쳐 인접한 9개의 공간 위치(Spatial Position)를 처리한다.

국소 연결성(Local Connectivity)은 고차원 공간 데이터(High-Dimensional Spatial Data)를 처리하는 데 필요한 연결의 개수를 크게 감소시킨다. 대규모 이미지를 직접 처리하는 완전 연결 뉴런(Fully Connected Neuron)은 모든 입력 요소로부터 정보를 전달받아야 하지만, 합성곱 뉴런(Convolutional Neuron)은 제한된 이웃 영역만을 처리한다. 이러한 구조적 제약(Structural Constraint)은 불필요한 연결을 감소시키고 특징 추출(Feature Extraction) 과정에서 신경망이 의미 있는 국소적 관계(Local Relationship)에 집중하도록 유도한다.

매개변수 공유(Parameter Sharing)는 여러 공간 위치에 동일한 학습 가능한 필터 가중치(Trainable Filter Weight)를 적용함으로써 국소성의 원리를 확장한다. 각각의 국소 영역에 대해 독립적인 매개변수(Independent Parameter)를 학습하는 대신, 합성곱 계층은 입력 특징 맵(Input Feature Map) 전체에 공통된 커널 가중치(Kernel Weight) 집합을 반복적으로 적용한다. 결과적으로 특정 공간 위치에서 학습된 특징 검출기(Feature Detector)는 다른 위치에 나타나는 유사한 패턴에도 반응할 수 있다.

국소성과 매개변수 공유 사이의 관계는 수직 경계선(Vertical Edge)을 검출하도록 설계된 필터를 고려함으로써 이해할 수 있다. 매개변수 공유가 없는 국소 연결 계층(Locally Connected Layer)은 서로 다른 이미지 영역에 대해 개별적인 경계선 검출 가중치(Edge Detection Weight)를 학습해야 한다. 반면, 합성곱 계층은 이미지 전체에서 유사한 수직 구조(Vertical Structure)를 검출할 수 있는 공유 필터(Shared Filter)를 학습함으로써 매개변수 중복성(Parameter Redundancy)을 크게 감소시키고 학습 효율성(Learning Efficiency)을 향상한다.

표준 합성곱 계층의 매개변수 개수(Parameter Count)는 커널 높이(Kernel Height), 커널 너비(Kernel Width), 입력 채널, 출력 채널(Output Channel)에 의해 결정된다. 예를 들어, 32개의 입력 채널과 64개의 출력 채널을 가지며 3×3 커널을 사용하는 합성곱 계층은 18,432개의 학습 가능한 커널 가중치를 포함한다. 각 출력 채널에 하나의 편향(Bias)을 추가하면 입력의 공간 해상도(Spatial Resolution)와 관계없이 전체 학습 가능한 매개변수(Trainable Parameter)의 개수는 18,496개가 된다.

반면, 매개변수 공유가 없는 국소 연결 계층은 모든 출력 공간 위치(Output Spatial Position)에 대해 독립적인 가중치를 필요로 한다. 출력이 56 × 56개의 공간 위치를 포함하고 동일한 채널 및 커널 구성(Kernel Configuration)을 사용하는 경우, 해당 계층은 편향을 포함하기 전에 57,802,752개의 커널 가중치를 필요로 한다. 이러한 비교는 국소성만으로는 합성곱 아키텍처(Convolutional Architecture)가 제공하는 완전한 매개변수 효율성(Parameter Efficiency)을 확보할 수 없다는 것을 보여준다.

매개변수 공유는 모든 합성곱 필터(Convolutional Filter)가 동일한 가중치를 사용한다는 것을 의미하지 않는다. 일반적으로 각 출력 채널은 자체적인 학습 가능한 필터(Trainable Filter)를 가지므로 서로 다른 채널이 다양한 공간 패턴(Spatial Pattern)에 특화될 수 있다. 매개변수 공유는 각 필터 내부에서 서로 다른 공간 위치에 걸쳐 이루어진다. 이러한 구분은 CNN이 위치 특화 연결성(Position-Specific Connectivity)과 관련된 과도한 매개변수 요구량(Parameter Requirement)을 방지하면서 다양한 특징 표현(Feature Representation)을 유지할 수 있도록 한다.

공유 필터를 반복적으로 적용하면 검출된 패턴(Detected Pattern)의 공간적 배열(Spatial Arrangement)을 보존하는 특징 맵(Feature Map)이 생성된다. 학습된 필터(Learned Filter)가 특정 구조에 강하게 반응하면 해당 활성화 값(Activation Value)은 입력 표현 내부에서 그 구조가 나타나는 위치를 나타낸다. 이러한 공간적 대응 관계(Spatial Correspondence)는 의미론적 인식(Semantic Recognition)과 시각 특징(Visual Feature)의 정확한 위치 추정(Localization)을 모두 필요로 하는 컴퓨터 비전 작업(Computer Vision Task)에서 특히 중요하다.

이동 등변성(Translation Equivariance)은 합성곱(Convolution)과 매개변수 공유에 관련된 중요한 수학적 특성(Mathematical Property)이다. 적절한 조건에서 입력 패턴(Input Pattern)을 이동시키면 해당 합성곱 반응(Convolutional Response)도 동일한 크기만큼 이동한다. 이러한 특성은 개별 이미지 영역(Image Region)에 서로 다른 변환 규칙(Transformation Rule)을 할당하는 대신, 모든 공간 위치에 동일한 필터 가중치를 일관되게 적용하기 때문에 발생한다.

그러나 이동 등변성은 이동 불변성(Translation Invariance)과 동일하지 않다. 등변적 표현(Equivariant Representation)은 입력이 이동할 때 예측 가능한 방식으로 변화하는 반면, 불변적 표현(Invariant Representation)은 변경되지 않고 유지된다. 스트라이드(Stride)가 1인 표준 합성곱은 적절한 경계 조건(Boundary Condition)에서 이동 등변성을 지원한다. 반면, 풀링(Pooling), 스트라이드 합성곱(Strided Convolution), 패딩(Padding), 전역 집계(Global Aggregation)는 전체 아키텍처에서 달성되는 등변성 또는 불변성의 정도에 영향을 미친다.

국소성과 매개변수 공유의 결합은 강력한 아키텍처적 귀납 편향(Architectural Inductive Bias)을 도입한다. 귀납 편향은 학습 알고리즘(Learning Algorithm)이 특정 유형의 해법(Solution)을 찾도록 유도하는 일련의 가정(Assumption)을 의미한다. CNN은 국소적인 공간 관계가 유용한 정보를 포함하고 있으며, 유사한 시각 패턴(Visual Pattern)이 서로 다른 위치에서 나타날 수 있다고 가정한다. 이러한 가정은 가설 공간(Hypothesis Space)을 제한하며, 기반 데이터(Underlying Data)의 특성과 일치하는 경우 일반화 성능(Generalization Performance)을 향상할 수 있다.

매개변수 공유는 학습 과정에서 통계적 효율성(Statistical Efficiency)을 향상할 수도 있다. 공유 합성곱 필터(Shared Convolutional Filter)는 수많은 학습 샘플(Training Sample)에 포함된 여러 공간 위치로부터 학습 신호(Learning Signal)를 전달받는다. 각 위치에서 유사한 패턴을 독립적으로 학습하는 대신, 신경망은 이러한 관측 정보(Observation)를 결합하여 공통된 가중치 집합을 최적화한다. 이러한 메커니즘(Mechanism)은 반복적으로 나타나는 시각 구조(Recurring Visual Structure)를 효과적으로 학습하는 데 필요한 학습 데이터(Training Data)의 양을 감소시킬 수 있다.

역전파(Backpropagation) 과정에서 공유 커널 가중치(Shared Kernel Weight)와 관련된 기울기(Gradient)는 해당 가중치가 순방향 연산(Forward Computation)에 참여하는 모든 공간 위치로부터 발생하는 기여분(Contribution)을 누적한다. 학습 배치(Training Batch) 내부의 서로 다른 이미지로부터 발생하는 기여분 역시 손실 축소 방식(Loss Reduction Method)에 따라 결합된다. 이렇게 생성된 기울기는 여러 입력 영역(Input Region)과 학습 예제(Training Example)에 걸쳐 유용한 필터 구성(Filter Configuration)을 형성하도록 최적화 과정(Optimization Process)을 유도한다.

국소성이 CNN이 작은 공간 패턴만을 표현할 수 있다는 것을 의미하지는 않는다. 여러 합성곱 계층을 적층(Stacking)하면 더 깊은 특징 활성화(Feature Activation)의 수용 영역이 점진적으로 확장된다. 예를 들어, 스트라이드와 팽창률이 모두 1인 두 개의 연속적인 3×3 합성곱은 원본 입력의 5×5 위치에 해당하는 이론적 수용 영역(Theoretical Receptive Field)을 생성한다. 추가적인 계층은 점차 넓어지는 공간적 관계가 학습된 표현(Learned Representation)에 영향을 미칠 수 있도록 한다.

이러한 수용 영역의 점진적인 확장(Progressive Expansion)은 계층적 특징 학습(Hierarchical Feature Learning)을 지원한다. 초기 합성곱 계층은 일반적으로 경계선, 색상 변화(Color Transition), 방향성 기울기(Directional Gradient)와 같은 기본적인 구조에 반응한다. 중간 계층(Intermediate Layer)은 이러한 반응을 질감, 윤곽선(Contour), 기하학적 구성 요소(Geometric Component)로 결합한다. 더 깊은 계층(Deeper Layer)은 넓은 영역으로부터 정보를 통합하여 객체 구조(Object Structure), 문맥적 관계(Contextual Relationship), 작업 특화 의미적 특성(Task-Specific Semantic Characteristic)을 표현할 수 있다.

이러한 장점에도 불구하고 국소성과 매개변수 공유는 몇 가지 제한사항(Limitation)을 발생시킨다. 일부 시각 작업(Visual Task)은 서로 멀리 떨어진 공간 영역 사이의 직접적인 상호작용(Direct Interaction)이나 위치 의존적 처리(Position-Dependent Processing)를 필요로 한다. 전통적인 합성곱 계층은 자체 수용 영역을 벗어나는 관계를 직접적으로 포착할 수 없으며, 동일한 국소 패턴(Local Pattern)이 절대적인 공간 위치(Absolute Spatial Position)에 따라 서로 다른 의미를 가지는 상황에서는 공유 필터가 이를 충분히 표현하지 못할 수 있다.

현대적인 CNN 아키텍처(Modern CNN Architecture)는 더 큰 커널(Larger Kernel), 팽창 합성곱(Dilated Convolution), 잔차 연결(Residual Connection), 다중 스케일 특징 통합(Multiscale Feature Integration), 어텐션 메커니즘(Attention Mechanism)을 통해 이러한 제한사항을 해결한다. 이러한 접근 방식은 국소 연결성과 공유 매개변수(Shared Parameter)의 효율성을 완전히 포기하지 않으면서 문맥 정보(Contextual Information)를 확장하거나 정보 전파(Information Propagation)를 개선한다. 필요한 경우 좌표 채널(Coordinate Channel) 또는 기타 명시적인 공간 표현(Explicit Spatial Representation)을 통해 위치 의존적 정보(Position-Dependent Information)를 도입할 수도 있다.

실용적인 컴퓨터 비전 시스템(Practical Computer Vision System)에서 국소성과 매개변수 공유의 적합성은 대상 응용 분야(Target Application)의 물리적 특성(Physical Characteristic)에 따라 달라진다. 산업용 검사 시스템(Industrial Inspection System)은 서로 다른 위치에서 반복적으로 나타나는 결함(Defect), 질감, 기하학적 구조를 처리하는 경우가 많으므로 공유 합성곱 필터가 매우 효과적이다. 그러나 고정된 검사 영역(Fixed Inspection Zone)이나 위치 특화 허용오차(Location-Specific Tolerance)를 고려해야 하는 응용 분야에서는 추가적인 위치 인식 처리 메커니즘(Position-Aware Processing Mechanism)을 활용하는 것이 유용할 수 있다.

궁극적으로 매개변수 공유와 국소성은 합성곱 표현 학습(Convolutional Representation Learning)의 구조적 기반(Structural Foundation)을 확립한다. 국소성은 특징 추출을 의미 있는 공간 이웃 영역(Spatial Neighborhood)으로 제한하는 반면, 매개변수 공유는 서로 다른 위치에 걸쳐 일관된 패턴 인식(Pattern Recognition)을 가능하게 한다. 이러한 두 원리가 매개변수 효율성, 수용 영역의 발전(Receptive Field Development), 기울기 누적(Gradient Accumulation), 일반화(Generalization)에 미치는 복합적인 영향은 CNN이 컴퓨터 비전(Computer Vision)과 공간 데이터 처리(Spatial Data Processing)에서 여전히 중요한 아키텍처로 활용되는 이유를 설명한다.

## 04.04 CNN Forward Pass [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(Convolutional Neural Network, CNN)의 순전파(Forward Pass)는 입력 데이터(Input Data)를 출력 예측(Output Prediction)으로 변환하는 연산 과정(Computational Process)이다. 이 과정에서 정보는 입력 계층(Input Layer)으로부터 연속적인 합성곱 계층(Convolutional Layer), 활성화 계층(Activation Layer), 정규화 계층(Normalization Layer), 풀링 계층(Pooling Layer), 예측 계층(Prediction Layer)을 통해 전파된다. 각 연산은 신경망의 학습 가능한 매개변수(Trainable Parameter)를 직접 갱신하지 않으면서 점차 의미 있는 특징 표현(Feature Representation)을 구성하는 데 기여한다.

순전파는 신경망 아키텍처(Neural Network Architecture)와 호환되는 텐서 형식(Tensor Format)으로 입력 데이터를 준비하는 과정에서 시작된다. 디지털 이미지(Digital Image)는 일반적으로 공간 차원(Spatial Dimension)과 색상 채널(Color Channel)을 사용하여 표현되며, 여러 이미지는 배치(Batch)로 구성된다. PyTorch와 같은 프레임워크(Framework)에서 이미지 텐서(Image Tensor)는 일반적으로 배치 크기(Batch Size), 채널(Channel), 높이(Height), 너비(Width)를 나타내는 NCHW 형식을 따르는 반면, TensorFlow는 일반적으로 NHWC 형식을 사용한다.

합성곱 신경망에 입력되기 전에 입력 이미지(Input Image)는 크기 조정(Resizing), 수치적 스케일링(Numerical Scaling), 정규화(Normalization)와 같은 전처리 연산(Preprocessing Operation)을 거치는 경우가 많다. 이러한 연산은 학습 샘플(Training Sample)과 추론 샘플(Inference Sample) 사이에서 일관된 입력 차원(Input Dimension)과 수치 분포(Numerical Distribution)를 확립한다. 학습 환경(Training Environment)과 배포 환경(Deployment Environment) 사이의 불일치가 신경망 예측(Network Prediction)의 품질과 신뢰성(Reliability)에 상당한 영향을 미칠 수 있으므로 적절한 전처리가 필수적이다.

첫 번째 합성곱 계층은 국소 공간 영역(Local Spatial Region)에 학습 가능한 필터(Trainable Filter)를 적용하여 입력 텐서(Input Tensor)를 처리한다. 각 필터는 관련 채널에 걸쳐 인접한 입력값(Input Value)의 가중 결합(Weighted Combination)을 계산하고 선택적으로 편향(Bias)을 추가한다. 대부분의 딥러닝 프레임워크(Deep Learning Framework)에서 이러한 연산은 수학적으로 커널을 반전시키는 합성곱(Convolution)이 아니라 교차 상관(Cross-Correlation)으로 구현되지만, 관례적으로 합성곱이라고 부른다.

224 × 224의 공간 차원을 가진 RGB 이미지 16개를 포함하는 입력 배치(Input Batch)를 고려해 보자. NCHW 규약(Convention)을 사용하면 입력 텐서는 16 × 3 × 224 × 224의 형상(Shape)을 가진다. 32개의 필터와 3×3 커널(Kernel), 스트라이드(Stride) 1, 팽창률(Dilation) 1, 패딩(Padding) 1을 사용하는 합성곱 계층은 이러한 텐서를 16 × 32 × 224 × 224의 차원을 가진 출력 텐서(Output Tensor)로 변환한다.

각 출력 채널(Output Channel)은 입력 내부의 공간 패턴(Spatial Pattern)에 대한 개별 합성곱 필터(Convolutional Filter)의 반응(Response)을 나타낸다. 학습 초기 단계(Initial Training Stage)에서 이러한 필터는 가중치(Weight)가 무작위로 초기화(Random Initialization)되어 있으므로 상대적으로 구조화되지 않은 반응(Unstructured Response)을 생성할 수 있다. 학습이 진행됨에 따라 필터는 경계선(Edge), 방향성 기울기(Directional Gradient), 질감(Texture), 색상 변화(Color Transition)와 같은 유용한 시각적 특성(Visual Characteristic)에 대한 민감도(Sensitivity)를 발전시킬 수 있다.

합성곱에 의해 생성된 수치 값(Numerical Value)은 이후 활성화 함수(Activation Function)를 통해 처리된다. 예를 들어, 정류 선형 유닛(Rectified Linear Unit, ReLU)은 양수 반응(Positive Response)을 유지하면서 음수 값을 0으로 대체한다. 이러한 비선형 변환(Nonlinear Transformation)은 특징 텐서(Feature Tensor)의 차원을 유지하면서 연속적인 선형 연산(Linear Operation)이나 아핀 연산(Affine Operation)만으로는 표현할 수 없는 복잡한 관계(Complex Relationship)를 신경망이 표현할 수 있도록 한다.

정규화 계층(Normalization Layer)은 중간 활성화 분포(Intermediate Activation Distribution)를 조절하기 위해 순전파 과정에 자주 포함된다. 배치 정규화(Batch Normalization)는 일반적으로 학습 과정에서 채널별 통계량(Channel-Wise Statistics)을 계산하고, 정규화를 수행한 후 학습 가능한 스케일링(Scaling) 및 이동(Shifting)을 적용한다. 추론(Inference) 과정에서는 일반적으로 이전에 누적된 이동 통계량(Running Statistics)을 사용하므로 현재 배치의 통계량에 의존하지 않고 개별 샘플(Individual Sample)을 처리할 수 있다.

풀링 연산(Pooling Operation)은 인접한 활성화 값(Activation Value)을 집계(Aggregation)하여 중간 특징 맵(Intermediate Feature Map)의 공간 차원을 감소시킨다. 최대 풀링(Max Pooling)은 각 국소 윈도우(Local Window) 내부에서 가장 큰 반응을 선택하는 반면, 평균 풀링(Average Pooling)은 평균 반응(Mean Response)을 계산한다. 패딩 없이 스트라이드 2를 사용하는 2×2 풀링 연산은 앞서 생성된 텐서를 16 × 32 × 112 × 112의 차원으로 변환한다.

첫 번째 합성곱 블록(Convolutional Block)의 출력은 다음 블록의 입력이 되며, 추가적인 필터는 이전에 학습된 특징(Learned Feature)의 더욱 복잡한 조합을 추출한다. 예를 들어, 64개의 필터를 포함하는 두 번째 합성곱 계층은 특징 텐서를 16 × 64 × 112 × 112의 차원으로 변환할 수 있다. 또 다른 풀링 연산을 적용하면 64개의 특징 채널(Feature Channel)을 유지하면서 공간 차원이 56 × 56으로 감소한다.

정보가 연속적인 합성곱 블록을 통해 전파됨에 따라 신경망은 계층적 특징 표현(Hierarchical Feature Representation)을 점진적으로 발전시킨다. 초기 계층(Early Layer)은 일반적으로 기본적인 시각 패턴(Elementary Visual Pattern)을 추출하는 반면, 중간 계층(Intermediate Layer)은 이러한 패턴을 질감, 윤곽선(Contour), 구조적 구성 요소(Structural Component)로 결합한다. 더 깊은 계층(Deeper Layer)은 더욱 넓은 문맥 정보(Contextual Information)를 통합하고 객체 범주(Object Category), 의미론적 관계(Semantic Relationship), 작업 특화 특성(Task-Specific Characteristic)과 관련된 표현을 발전시킬 수 있다.

순전파가 더 깊은 합성곱 계층을 통해 진행됨에 따라 출력 활성화 값(Output Activation)의 수용 영역(Receptive Field)은 확장된다. 각각의 후속 연산(Subsequent Operation)은 이전 특징 맵의 여러 위치에서 발생한 정보를 결합한다. 결과적으로 더 깊은 계층의 활성화 값은 원본 입력(Original Input)의 점차 넓어지는 영역에 의존할 수 있으며, 이를 통해 단일 소형 합성곱 커널(Small Convolutional Kernel)만으로는 포착할 수 없는 공간적 관계(Spatial Relationship)를 신경망이 표현할 수 있다.

현대적인 CNN 아키텍처(Modern CNN Architecture)는 순방향 연산 과정(Forward Computational Process)에 잔차 연결(Residual Connection)을 자주 포함한다. 잔차 블록(Residual Block)은 텐서 차원이 서로 호환되는 경우 원소별 덧셈(Element-Wise Addition)을 통해 변환된 특징 표현(Transformed Feature Representation)과 원래 입력(Original Input)을 결합한다. 필요한 경우 투영 연산(Projection Operation)을 통해 채널 개수(Channel Count)나 공간 차원을 조정함으로써 유용한 이전 표현(Earlier Representation)을 보존하면서 정보가 더 깊은 신경망을 통해 전파될 수 있도록 한다.

순전파는 엄격한 순차적 구조(Sequential Structure)를 따르는 대신 병렬 연산 분기(Parallel Computational Branch)를 포함할 수도 있다. 다중 스케일 아키텍처(Multiscale Architecture)는 서로 다른 커널 크기(Kernel Size), 해상도(Resolution), 변환 메커니즘(Transformation Mechanism)을 사용하여 특징 표현을 처리한다. 이렇게 생성된 출력은 연결(Concatenation), 덧셈(Addition), 학습 기반 융합(Learned Fusion)을 통해 결합될 수 있으며, 이를 통해 신경망은 여러 공간 스케일(Spatial Scale)에서 얻은 상호 보완적인 정보(Complementary Information)를 통합할 수 있다.

합성곱 백본(Convolutional Backbone)이 특징 추출(Feature Extraction)을 완료하면 생성된 표현은 작업 특화 예측 헤드(Task-Specific Prediction Head)로 전달된다. 이미지 분류 신경망(Image Classification Network)에서는 전역 평균 풀링(Global Average Pooling, GAP)을 사용하여 각각의 특징 채널을 하나의 수치 값으로 축소하는 경우가 많다. 따라서 16 × 64 × 56 × 56의 차원을 가진 텐서는 각 이미지에 대해 64개의 값을 포함하는 압축된 특징 표현(Compact Feature Representation)으로 변환될 수 있다.

완전 연결 분류 계층(Fully Connected Classification Layer)은 이후 이러한 특징 벡터(Feature Vector)를 로짓(Logit)이라고 하는 클래스별 수치 점수(Class-Specific Numerical Score)로 변환한다. 10개의 범주를 포함하는 분류 문제(Classification Problem)에서 출력 텐서는 16 × 10의 차원을 가진다. 각 로짓은 정규화되지 않은 클래스 점수(Unnormalized Class Score)를 나타내며, 이러한 점수 사이의 관계는 서로 다른 출력 범주(Output Category)에 대한 신경망의 상대적인 선호도(Relative Preference)를 결정한다.

소프트맥스 함수(Softmax Function)는 분류 로짓(Classification Logit)을 상호 배타적인 범주(Mutually Exclusive Category)에 대한 정규화된 확률 분포(Normalized Probability Distribution)로 변환할 수 있다. 그러나 학습 과정에서 많은 교차 엔트로피 손실(Cross-Entropy Loss) 구현은 원시 로짓(Raw Logit)을 입력으로 받아 필요한 로그 정규화(Logarithmic Normalization)를 내부적으로 수행한다. 이러한 손실 함수(Loss Function) 이전에 불필요하게 소프트맥스를 적용하면 의도된 수학적 연산(Mathematical Computation)이 변경되고 수치적 안정성(Numerical Stability)에 부정적인 영향을 미칠 수 있다.

객체 검출(Object Detection)과 의미론적 분할(Semantic Segmentation)의 경우 순전파는 서로 다른 형태의 출력 표현(Output Representation)을 생성한다. 객체 검출 신경망(Detection Network)은 일반적으로 경계 상자 좌표(Bounding Box Coordinate), 클래스 점수(Class Score), 그리고 필요한 경우 추가적인 신뢰도 추정값(Confidence Estimate)을 생성한다. 분할 신경망(Segmentation Network)은 이미지 영역(Image Region)이나 개별 픽셀(Individual Pixel)에 대응하는 공간적으로 구성된 예측(Spatially Organized Prediction)을 생성하며, 공간 해상도를 복원하기 위해 업샘플링(Upsampling)과 특징 융합(Feature Fusion)을 사용하는 경우가 많다.

학습 과정에서 순전파를 통해 생성된 예측값(Prediction)은 적절한 손실 함수를 사용하여 실제 정답 데이터(Ground-Truth Target)와 비교된다. 분류 작업(Classification Task)은 일반적으로 교차 엔트로피 손실을 사용하는 반면, 회귀 작업(Regression Task)은 평균 제곱 오차(Mean Squared Error, MSE) 또는 평균 절대 오차(Mean Absolute Error, MAE)를 사용할 수 있다. 이렇게 생성된 손실(Loss)은 예측 오차(Prediction Error)를 정량화하고 후속 역전파(Backward Pass) 과정에서 기울기 계산(Gradient Computation)을 수행하기 위한 시작점을 제공한다.

순전파가 학습 가능한 가중치(Trainable Weight)를 직접 갱신하지는 않지만, 학습 모드(Training Mode)의 연산은 특정 내부 신경망 상태(Internal Network State)를 변경할 수 있다. 배치 정규화는 이동 통계량을 갱신할 수 있으며, 드롭아웃(Dropout)은 규제(Regularization)를 지원하기 위해 선택된 활성화 값을 무작위로 비활성화한다. 이러한 동작은 드롭아웃이 비활성화되고 정규화가 일반적으로 저장된 통계량(Stored Statistics)에 의존하여 더욱 일관된 예측을 생성하는 추론 모드(Inference Mode)와 차이를 보인다.

자동 미분 프레임워크(Automatic Differentiation Framework)는 학습 순전파(Training Forward Pass) 과정에서 관련된 연산을 기록한다. 역전파(Backpropagation) 과정에서 기울기를 계산하는 데 필요한 중간 텐서(Intermediate Tensor)와 연산 의존성(Operation Dependency)은 요구사항에 따라 유지된다. 추론 과정에서는 일반적으로 기울기 추적(Gradient Tracking)을 비활성화할 수 있으며, 이를 통해 의도된 수학적 예측 과정(Mathematical Prediction Process)을 변경하지 않으면서 메모리 사용량(Memory Consumption)과 계산 오버헤드(Computational Overhead)를 감소시킬 수 있다.

CNN 순전파의 실용적인 구현(Practical Implementation)을 위해서는 텐서 차원(Tensor Dimension), 수치 정밀도(Numerical Precision), 장치 배치(Device Placement), 연산 의존성(Computational Dependency)을 신중하게 관리해야 한다. 중간 텐서 형상(Intermediate Tensor Shape)과 활성화 분포(Activation Distribution)를 모니터링하면 호환되지 않는 채널 구성(Channel Configuration), 의도하지 않은 공간 축소(Spatial Reduction), 수치적 불안정성(Numerical Instability)을 식별하는 데 도움이 된다. 이러한 검사는 사용자 정의 합성곱 블록(Custom Convolutional Block)을 구성하거나 사전 학습된 신경망 구성 요소(Pretrained Network Component)를 통합할 때 특히 유용하다.

순전파의 계산 비용(Computational Cost)은 입력 해상도(Input Resolution), 배치 크기, 커널 차원(Kernel Dimension), 채널 개수, 아키텍처 복잡도(Architectural Complexity)에 따라 달라진다. 하드웨어 가속기(Hardware Accelerator)는 병렬 연산(Parallel Computation)과 최적화된 합성곱 알고리즘(Optimized Convolution Algorithm)을 통해 실행 효율성(Execution Efficiency)을 향상한다. 그럼에도 불구하고 실제 추론 지연시간(Inference Latency)은 메모리 대역폭(Memory Bandwidth), 연산자 융합(Operator Fusion), 수치 정밀도, 처리 장치(Processing Device) 사이의 데이터 전송(Data Transfer)과 관련된 오버헤드에도 의존한다.

궁극적으로 CNN 순전파는 상호 연결된 연산(Interconnected Computational Operation)을 통해 입력 데이터를 작업 특화 예측(Task-Specific Prediction)으로 변환하는 전체 과정을 나타낸다. 텐서(Tensor), 합성곱 필터, 비선형 활성화(Nonlinear Activation), 공간 집계(Spatial Aggregation), 예측 헤드(Prediction Head)가 어떻게 상호작용하는지를 이해하는 것은 신경망 구현(Network Implementation), 학습 진단(Training Diagnostics), 역전파 분석(Backpropagation Analysis), 추론 최적화(Inference Optimization), 실용적인 컴퓨터 비전 배포(Practical Computer Vision Deployment)를 위한 필수적인 기반을 확립한다.

## 04.05 Backpropagation in CNNs [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(Convolutional Neural Network, CNN)의 역전파(Backpropagation)는 학습 가능한 매개변수(Trainable Parameter)가 신경망의 예측 오차(Prediction Error)에 어떠한 영향을 미치는지를 결정하기 위해 사용되는 연산 과정(Computational Process)이다. 역전파는 손실 함수(Loss Function)로부터 연속적인 신경망 계층(Neural Network Layer)을 통해 기울기 정보(Gradient Information)를 역방향으로 전파한다. 이러한 기울기(Gradient)는 학습 과정에서 최적화 알고리즘(Optimization Algorithm)이 합성곱 필터(Convolutional Filter), 편향(Bias), 기타 학습 가능한 매개변수를 조정하는 데 필요한 정보를 제공한다.

역전파 과정은 순전파(Forward Pass)가 완료된 이후에 시작된다. 순전파 과정에서는 입력 이미지(Input Image)가 상호 연결된 연산(Interconnected Computational Operation)을 통해 예측값(Prediction)으로 변환된다. 이렇게 생성된 예측값은 적절한 손실 함수를 사용하여 실제 정답 데이터(Ground-Truth Target)와 비교된다. 계산된 손실(Loss)은 예측 오차에 대한 정량적 측정값(Quantitative Measure)을 제공하고 신경망 전체에 걸쳐 기울기를 계산하기 위한 시작점을 확립한다.

역전파의 수학적 기반(Mathematical Foundation)은 미분의 연쇄 법칙(Chain Rule of Differentiation)이다. CNN은 여러 개의 상호 연결된 변환(Interconnected Transformation)으로 구성되므로 개별 매개변수(Parameter)가 최종 손실(Final Loss)에 미치는 영향은 해당 매개변수와 신경망 출력(Network Output)을 연결하는 연산에 따라 달라진다. 연쇄 법칙은 기울기 정보가 계산 그래프(Computational Graph)를 통해 역방향으로 전파될 때 국소 미분값(Local Derivative)을 결합함으로써 이러한 의존 관계(Dependency)를 체계적으로 평가할 수 있도록 한다.

분류 신경망(Classification Network)에서 역전파 과정은 일반적으로 출력 로짓(Output Logit)과 관련된 기울기로부터 시작된다. 소프트맥스 정규화(Softmax Normalization)가 교차 엔트로피 손실(Cross-Entropy Loss)과 결합되는 경우, 각 로짓에 대한 기울기는 손실 집계 방식(Loss Reduction Method)에 따라 예측된 클래스 확률(Predicted Class Probability)과 목표 확률(Target Probability) 사이의 차이에 해당한다. 이러한 기울기는 분류 오차(Classification Error)를 감소시키기 위해 출력 점수(Output Score)가 어떻게 변화해야 하는지를 나타낸다.

기울기 정보가 완전 연결 예측 계층(Fully Connected Prediction Layer)에 도달하면 해당 계층의 가중치(Weight), 편향, 입력 특징(Input Feature)에 대한 미분값(Derivative)을 계산하는 데 사용된다. 가중치 기울기(Weight Gradient)는 입력 활성화 값(Input Activation)과 후속 연산(Subsequent Operation)으로부터 전달받은 기울기에 의존한다. 이후 입력 기울기(Input Gradient)는 이전 계층(Earlier Layer)을 향해 전파되며, 이를 통해 합성곱 백본(Convolutional Backbone)은 최종 예측 목적(Final Prediction Objective)과 관련된 학습 신호(Learning Signal)를 전달받을 수 있다.

합성곱 계층(Convolutional Layer)을 통한 역전파는 합성곱 필터가 여러 공간 위치(Spatial Position)에 걸쳐 동작하기 때문에 구조적으로 더욱 복잡하다. 각각의 학습 가능한 커널 가중치(Trainable Kernel Weight)는 특징 맵(Feature Map) 내부의 수많은 출력 활성화 값(Output Activation)에 기여한다. 따라서 개별 커널 가중치(Kernel Weight)와 관련된 기울기는 순방향 연산(Forward Computation) 과정에서 해당 가중치가 적용된 모든 공간 위치로부터 발생하는 기여분(Contribution)을 누적해야 한다.

32개의 입력 채널(Input Channel), 64개의 출력 채널(Output Channel), 3×3 커널(Kernel)을 포함하는 합성곱 계층을 고려해 보자. 이 계층은 편향을 제외하고 18,432개의 학습 가능한 커널 가중치를 포함한다. 역전파 과정에서 각각의 가중치는 관련 공간 위치와 학습 샘플(Training Sample)로부터 기울기 기여분(Gradient Contribution)을 전달받는다. 이렇게 생성된 기울기 텐서(Gradient Tensor)는 해당 커널 가중치 텐서(Kernel Weight Tensor)와 동일한 차원(Dimension)을 가지므로 체계적인 매개변수 갱신(Parameter Update)이 가능하다.

합성곱 커널 가중치에 대한 기울기는 해당 입력 활성화 값과 출력 활성화 값의 기울기를 결합하여 계산된다. 이러한 기여분은 적용 가능한 공간 위치와 배치 요소(Batch Element)에 걸쳐 합산된다. 이러한 누적 과정(Accumulation Process)은 매개변수 공유(Parameter Sharing)의 원리를 반영하며, 각 합성곱 필터가 전체 학습 데이터(Training Data)에서 여러 차례 나타나는 관련 시각 패턴(Visual Pattern)으로부터 학습할 수 있도록 한다.

편향 기울기(Bias Gradient)는 각각의 출력 채널과 관련된 공간 차원(Spatial Dimension) 및 학습 샘플에 걸쳐 출력 기울기(Output Gradient)를 누적하여 계산된다. 합성곱 편향(Convolutional Bias)은 일반적으로 해당 채널 내부의 모든 공간 위치에서 공유되므로 편향의 기울기는 이러한 위치들이 손실에 미치는 종합적인 영향(Combined Influence)을 나타낸다. 이렇게 생성된 편향 기울기 벡터(Bias Gradient Vector)는 각 출력 채널에 대해 하나의 값을 포함한다.

합성곱 계층을 통한 역전파는 입력 텐서(Input Tensor)에 대한 기울기도 계산해야 한다. 이러한 기울기는 이전 특징 표현(Earlier Feature Representation)이 예측 오차에 어떠한 영향을 미쳤는지를 결정한다. 이 계산은 현재 커널 가중치를 사용하여 합성곱 연결 구조(Convolutional Connectivity Structure)를 통해 출력 기울기 정보를 분배하며, 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation), 입력 및 출력 채널의 배열(Arrangement)을 고려한다.

입력 기울기 연산(Input Gradient Operation)은 수학적으로 전치 합성곱(Transposed Convolution)과 관련되어 있으며, 이는 출력 위치(Output Position)로부터 대응되는 입력 위치(Input Position)를 향해 정보를 역방향으로 분배한다. 그러나 이러한 관계를 원래 합성곱 연산(Original Convolution)의 정확한 역연산(Exact Inversion)으로 해석해서는 안 된다. 역전파는 원본 이미지(Original Image)를 재구성하거나 순전파 과정에서 제거된 정보를 복원하는 것이 아니라 손실에 대한 미분값을 계산한다.

활성화 함수(Activation Function)는 합성곱 계층 사이에서 기울기가 전파되는 방식에 영향을 미친다. 정류 선형 유닛(Rectified Linear Unit, ReLU)의 경우 양수 입력값(Positive Input Value)은 1의 미분값을 가지며, 음수 입력값(Negative Input Value)은 0의 미분값을 가진다. 입력값이 0인 경우 딥러닝 프레임워크(Deep Learning Framework)는 일반적으로 사전에 정의된 미분 규약(Derivative Convention)을 사용한다. 결과적으로 기울기는 양수로 활성화된 요소를 통과하는 반면, 음수로 활성화된 위치에서는 억제된다.

기울기의 반복적인 억제(Gradient Suppression)는 일반적으로 죽은 ReLU 문제(Dying ReLU Problem)라고 알려진 상태를 발생시킬 수 있다. 뉴런(Neuron)이 지속적으로 음수의 활성화 이전 값(Pre-Activation Value)을 전달받으면 해당 뉴런의 매개변수는 활성화 경로(Activation Pathway)를 통해 유용한 기울기를 전달받지 못할 수 있다. 누설 정류 선형 유닛(Leaky ReLU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)과 같은 대안적인 활성화 함수(Alternative Activation Function)는 서로 다른 기울기 특성(Gradient Characteristic)을 제공하여 특정 신경망 구성(Network Configuration)에서 최적화 동작(Optimization Behavior)을 개선할 수 있다.

풀링 계층(Pooling Layer)은 추가적인 기울기 전파 메커니즘(Gradient Propagation Mechanism)을 도입한다. 최대 풀링(Max Pooling)을 통한 역전파 과정에서 각 풀링 출력(Pooled Output)과 관련된 기울기는 순전파 과정에서 최댓값으로 선택된 입력 위치로 전달된다. 해당 풀링 윈도우(Pooling Window) 내부의 다른 위치는 그 출력으로부터 기울기 기여분을 전달받지 않는다. 다만, 서로 중첩되는 풀링 윈도우(Overlapping Pooling Window)는 추가적인 기울기 기여분을 생성할 수 있다.

평균 풀링(Average Pooling)은 각 출력의 기울기를 해당 평균값 계산에 기여한 입력 요소(Input Element)에 걸쳐 분배한다. 네 개의 유효한 요소(Valid Element)를 포함하는 표준 2×2 평균 풀링 윈도우의 경우 각 입력은 해당 출력 기울기의 4분의 1을 전달받는다. 이러한 메커니즘은 최대 풀링보다 더욱 분산된 기울기 패턴(Distributed Gradient Pattern)을 생성하며, 평균화 연산(Averaging Operation)의 수학적 미분(Mathematical Derivative)을 반영한다.

정규화 계층(Normalization Layer) 역시 입력 활성화 값과 학습 가능한 변환 매개변수(Trainable Transformation Parameter)에 대한 기울기를 계산함으로써 역전파에 참여한다. 배치 정규화(Batch Normalization)는 학습 과정에서 채널별 평균(Channel-Wise Mean)과 분산(Variance)을 계산하는 데 사용되는 요소 사이에 의존 관계를 도입한다. 배치 정규화의 역방향 연산(Backward Computation)은 각각의 정규화된 채널(Normalized Channel)과 관련된 스케일링 매개변수(Scaling Parameter) 및 이동 매개변수(Shifting Parameter)의 기울기를 결정하면서 이러한 통계적 관계(Statistical Relationship)를 고려해야 한다.

잔차 연결(Residual Connection)은 깊은 합성곱 신경망(Deep Convolutional Neural Network)에서 기울기 전파를 위한 추가적인 경로(Pathway)를 제공한다. 잔차 블록(Residual Block)이 입력을 변환된 표현(Transformed Representation)에 직접 더하는 경우, 역전파 과정은 두 연산 분기(Computational Branch)를 통해 기울기 정보를 분배한다. 항등 경로(Identity Pathway)는 기울기가 잔차 분기(Residual Branch) 내부의 모든 변환을 통과하지 않고도 전파될 수 있도록 하여 더욱 깊은 아키텍처(Deeper Architecture)의 학습 가능성(Trainability)을 향상하는 데 기여한다.

깊은 CNN의 학습 과정에서 발생하는 주요 문제 중 하나는 기울기 소실 문제(Vanishing Gradient Problem)이다. 이는 기울기가 이전 계층을 향해 전파됨에 따라 기울기 크기(Gradient Magnitude)가 점진적으로 감소하는 현상이다. 지나치게 작은 기울기는 초기 합성곱 필터(Early Convolutional Filter)가 효과적으로 학습하는 것을 방해할 수 있다. 반대로 기울기 폭발(Exploding Gradient)은 기울기의 크기가 과도하게 증가하는 현상으로, 불안정한 매개변수 갱신(Unstable Parameter Update), 수치적 오버플로(Numerical Overflow), 최적화 과정에서의 발산(Divergence)을 발생시킬 수 있다.

적절한 가중치 초기화(Weight Initialization), 정규화(Normalization), 잔차 연결, 활성화 함수 선택(Activation Function Selection), 학습률 구성(Learning Rate Configuration)은 기울기 안정성(Gradient Stability)을 향상할 수 있다. He 초기화(He Initialization)는 관련 가정(Assumption)이 충족되는 조건에서 적절한 활성화 및 기울기 크기(Activation and Gradient Scale)를 유지하는 데 도움이 되므로 일반적으로 ReLU 기반 합성곱 신경망과 함께 사용된다. 학습 과정에서 불안정성(Instability)이 발생하는 경우 기울기 클리핑(Gradient Clipping)을 통해 지나치게 큰 기울기를 제한할 수도 있다.

현대적인 딥러닝 프레임워크(Modern Deep Learning Framework)는 자동 미분 시스템(Automatic Differentiation System)을 통해 역전파를 구현한다. 순전파 과정에서 이러한 시스템은 연산 의존성(Computational Dependency)을 기록하고 미분값 계산(Derivative Calculation)에 필요한 중간 정보(Intermediate Information)를 유지한다. 역방향 연산(Backward Operation)이 시작되면 프레임워크는 관련 계산 그래프를 역순(Reverse Order)으로 탐색하고 학습 가능한 매개변수와 기울기 계산이 필요한 기타 텐서(Tensor)에 대한 기울기를 계산한다.

역전파와 매개변수 최적화(Parameter Optimization)는 학습 과정(Training Process)에서 서로 구분되는 단계이다. 역전파는 기울기를 계산하는 반면, 확률적 경사 하강법(Stochastic Gradient Descent, SGD), Adam, AdamW와 같은 최적화 알고리즘은 이러한 기울기를 사용하여 매개변수 갱신을 결정한다. 학습 구현(Training Implementation)은 기울기 누적(Gradient Accumulation) 역시 올바르게 관리해야 하며, 연속적인 최적화 단계(Optimization Step) 사이에서 의도하지 않은 상호작용(Unintended Interaction)이 발생하지 않도록 적절한 시점에 이전에 누적된 기울기를 초기화해야 한다.

역전파의 계산 및 메모리 요구량(Computational and Memory Requirement)은 중간 활성화 값(Intermediate Activation), 매개변수 기울기(Parameter Gradient), 최적화기 상태(Optimizer State)를 관리해야 하므로 일반적으로 추론(Inference)보다 크다. 혼합 정밀도 학습(Mixed-Precision Training), 기울기 체크포인팅(Gradient Checkpointing), 기울기 누적과 같은 기법은 자원 활용 효율성(Resource Utilization)을 향상할 수 있다. 이러한 기법의 효과는 신경망 아키텍처(Neural Network Architecture), 수치적 안정성(Numerical Stability), 배치 구성(Batch Configuration), 사용 가능한 하드웨어 자원(Hardware Resource)에 따라 달라진다.

CNN 역전파의 실용적인 검증(Practical Validation)은 기울기 크기 모니터링(Gradient Magnitude Monitoring), 비유한 값(Nonfinite Value) 검출, 매개변수 갱신 검사(Parameter Update Inspection), 학습 손실(Training Loss)이 적절하게 감소하는지에 대한 확인을 포함한다. 수치적 기울기 검사(Numerical Gradient Checking)는 해석적 기울기(Analytical Gradient)와 유한 차분 근사(Finite-Difference Approximation)를 비교함으로써 사용자 정의 합성곱 연산(Custom Convolutional Operation)을 검증하는 데 도움이 된다. 이러한 진단(Diagnostics)은 특수 계층(Specialized Layer)을 구현하거나 불안정한 학습 동작(Unstable Training Behavior)을 조사할 때 특히 중요하다.

궁극적으로 역전파는 합성곱 신경망이 예측 오차를 상호 연결된 계층(Interconnected Layer)에 걸쳐 분배되는 의미 있는 학습 신호로 변환할 수 있도록 한다. 역전파와 국소 연결성(Local Connectivity), 매개변수 공유, 비선형 활성화(Nonlinear Activation), 풀링(Pooling), 최적화(Optimization)의 통합은 CNN이 점차 효과적인 공간 표현(Spatial Representation)을 발전시킬 수 있도록 한다. 이러한 과정을 이해하는 것은 CNN 구현(CNN Implementation), 학습 진단(Training Diagnostics), 아키텍처 개발(Architectural Development), 신뢰성 있는 컴퓨터 비전 엔지니어링(Reliable Computer Vision Engineering)을 위한 필수적인 기반을 제공한다.

## 04.06 CNN Visualization Basics [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(Convolutional Neural Network, CNN)의 시각화(Visualization)는 신경망이 시각 정보(Visual Information)를 처리하고 예측값(Prediction)을 생성하는 방식을 이해하기 위한 실용적인 접근 방식(Practical Approach)을 제공한다. 합성곱 신경망은 복잡한 수치적 표현(Numerical Representation)을 학습하지만, 시각화 기법(Visualization Technique)은 선택된 내부 값을 해석 가능한 형태(Interpretable Form)로 변환한다. 이러한 기법은 아키텍처 분석(Architectural Analysis), 학습 진단(Training Diagnostics), 특징 해석(Feature Interpretation), 잠재적인 예측 실패(Prediction Failure)의 식별을 지원한다.

CNN 시각화의 기본적인 목적(Fundamental Objective)은 입력 이미지(Input Image), 학습된 합성곱 필터(Learned Convolutional Filter), 중간 특징 맵(Intermediate Feature Map), 최종 신경망 출력(Final Network Output) 사이의 관계를 조사하는 것이다. 각 합성곱 계층(Convolutional Layer)은 입력을 공간적으로 구성된 활성화 반응(Spatially Organized Activation Response)의 집합으로 변환한다. 이러한 반응을 조사함으로써 개발자는 어떠한 시각 구조(Visual Structure)가 특정 신경망 구성 요소(Network Component)를 활성화하는지, 그리고 연속적인 계층에 걸쳐 표현(Representation)이 어떻게 발전하는지를 분석할 수 있다.

입력 시각화(Input Visualization)는 입력 데이터(Input Data)의 품질과 일관성(Consistency)이 후속 특징 추출(Feature Extraction)에 직접적인 영향을 미치므로 CNN 분석의 초기 단계를 구성한다. 이미지는 크기 조정(Resizing), 정규화(Normalization), 잘라내기(Cropping), 데이터 증강(Data Augmentation)과 같은 전처리 연산(Preprocessing Operation)의 이전과 이후에 검사되어야 한다. 이러한 검사는 예상하지 못한 색상 변환(Color Transformation), 잘못된 채널 순서(Channel Ordering), 왜곡된 공간 구조(Distorted Spatial Structure), 학습 입력(Training Input)과 추론 입력(Inference Input) 사이의 불일치를 식별하는 데 도움이 된다.

합성곱 필터 시각화(Convolutional Filter Visualization)는 합성곱 계층에서 학습된 학습 가능 커널 가중치(Trainable Kernel Weight)를 조사한다. 첫 번째 계층(First Layer)의 필터는 입력 채널(Input Channel)이 이미지의 색상 채널(Color Channel)에 직접적으로 대응하므로 상대적으로 해석하기 쉽다. 충분한 학습 이후 일부 필터는 방향성 경계선(Directional Edge), 색상 대비(Color Contrast), 밝기 변화(Intensity Transition), 기본적인 질감 패턴(Elementary Texture Pattern)과 관련된 인식 가능한 구조(Recognizable Structure)를 나타낼 수 있다.

RGB 입력 이미지(RGB Input Image)의 경우 3×3×3의 차원(Dimension)을 가진 첫 번째 계층의 합성곱 필터는 세 개의 색상 채널과 관련된 공간 가중치(Spatial Weight)를 포함한다. 이러한 가중치는 표시 가능한 수치 범위(Displayable Numerical Range)로 정규화되어 작은 색상 이미지(Color Image)로 표현될 수 있다. 그러나 독립적인 스케일링(Independent Scaling)은 약한 필터 구조(Weak Filter Structure)를 과장하고 절대적인 가중치 크기(Absolute Weight Magnitude)의 차이를 불분명하게 만들 수 있으므로 정규화 결과를 신중하게 해석해야 한다.

더 깊은 합성곱 계층(Deeper Convolutional Layer)의 필터를 시각화하는 것은 입력 채널이 직접 관찰할 수 있는 색상 구성 요소(Color Component)가 아니라 이전에 학습된 특징 표현(Previously Learned Feature Representation)에 대응하기 때문에 더욱 어렵다. 심층 필터(Deep Filter)는 수십 개 또는 수백 개의 중간 채널(Intermediate Channel)을 결합할 수 있다. 따라서 전체 필터를 일반적인 이미지로 표현하려고 시도하는 것보다 개별 커널 슬라이스(Kernel Slice), 채널별 가중치 크기(Channel-Wise Weight Magnitude), 집계된 필터 통계량(Aggregated Filter Statistics)을 조사하는 것이 더욱 유용한 정보를 제공할 수 있다.

특징 맵 시각화(Feature Map Visualization)는 입력 이미지가 합성곱 계층을 통과할 때 생성되는 활성화 값(Activation Value)에 초점을 맞춘다. 각 출력 채널(Output Channel)은 학습된 필터(Learned Filter)에 의해 생성된 반응의 공간적 배열(Spatial Arrangement)을 포함한다. 개별 특징 맵(Individual Feature Map)을 회색조 표현(Grayscale Representation) 또는 히트맵(Heatmap)으로 표시하면 개발자는 특정 특징이 어느 위치에서 강하게 반응하는지, 그리고 이러한 반응이 원본 입력(Original Input)의 구조와 어떻게 대응하는지를 조사할 수 있다.

112 × 112의 공간 차원(Spatial Dimension)을 가진 32개의 특징 맵을 생성하는 합성곱 계층을 고려해 보자. 각 채널은 활성화 특성(Activation Characteristic)을 조사하기 위해 독립적으로 분석될 수 있다. 일부 채널은 객체 경계(Object Boundary)에 강하게 반응하는 반면, 다른 채널은 질감(Texture), 배경 영역(Background Region), 시각 구조의 조합(Combination of Visual Structure)을 강조할 수 있다. 학습된 채널(Learned Channel)이 반드시 고유하게 식별 가능한 의미론적 개념(Semantic Concept)에 대응하는 것은 아니므로 이러한 해석은 근사적인 수준에 머무른다.

비선형 변환(Nonlinear Transformation) 이전과 이후의 활성화 시각화(Activation Visualization)는 합성곱 블록(Convolutional Block)의 동작에 대한 추가적인 통찰(Insight)을 제공한다. 합성곱 반응(Convolutional Response)을 해당 정류 선형 유닛(Rectified Linear Unit, ReLU)의 출력과 비교하면 어떠한 음수 반응(Negative Response)이 억제되고 어떠한 양수 반응(Positive Response)이 유지되는지를 확인할 수 있다. 정규화 계층(Normalization Layer)을 포함하는 유사한 비교는 정보가 신경망을 통해 전파됨에 따라 활성화 분포(Activation Distribution)가 어떻게 변화하는지를 조사하는 데 도움이 된다.

풀링 시각화(Pooling Visualization)는 공간 집계(Spatial Aggregation)가 특징 표현에 어떠한 영향을 미치는지를 보여준다. 최대 풀링(Max Pooling) 이전과 이후의 특징 맵을 비교하면 공간 해상도(Spatial Resolution)가 감소하는 동안 어떠한 강한 국소 반응(Strong Local Response)이 유지되는지를 확인할 수 있다. 평균 풀링(Average Pooling)은 인접한 값을 결합하여 더욱 부드럽게 집계된 표현(Aggregated Representation)을 생성한다. 이러한 비교는 차원 축소(Dimensionality Reduction)가 두드러진 구조(Prominent Structure)를 보존하면서 세밀한 공간 정보(Fine Spatial Detail)를 잠재적으로 제거할 수 있는 방식을 설명하는 데 도움이 된다.

계층별 시각화(Layer-Wise Visualization)는 CNN 아키텍처 내부의 계층적 특징 학습(Hierarchical Feature Learning)에 대한 더욱 폭넓은 이해를 제공한다. 초기 계층(Early Layer)은 일반적으로 기본적인 공간 패턴(Elementary Spatial Pattern)과 관련된 반응을 나타내는 반면, 중간 계층(Intermediate Layer)은 이러한 패턴을 더욱 복잡한 구조(Complex Structure)로 결합한다. 더 깊은 계층은 낮은 해상도를 가지지만 더욱 추상적인 표현(Abstract Representation)을 생성하는 경우가 많다. 다만, 실제 동작은 아키텍처(Architecture), 학습 목적(Training Objective), 데이터셋 특성(Dataset Characteristic)에 따라 달라진다.

활성화 분포(Activation Distribution)는 특징 맵 시각화를 보완하는 통계적 접근 방식(Statistical Approach)을 제공한다. 히스토그램(Histogram), 요약 통계량(Summary Statistics), 채널별 활성화 크기(Channel-Wise Activation Magnitude)는 특정 계층이 지나치게 큰 값(Excessively Large Value), 0에 가까운 반응(Near-Zero Response), 또는 특정 범위에 과도하게 집중된 분포(Highly Concentrated Distribution)를 생성하는지를 보여줄 수 있다. 이러한 특성을 모니터링(Monitoring)하면 신경망 개발 과정에서 잠재적인 수치적 불안정성(Numerical Instability), 비활성 채널(Inactive Channel), 부적절한 초기화(Inappropriate Initialization), 정규화 문제(Normalization Problem)를 식별하는 데 도움이 된다.

기울기 시각화(Gradient Visualization)는 역전파(Backpropagation) 과정에서 예측 오차(Prediction Error)가 중간 활성화 값(Intermediate Activation)과 학습 가능한 매개변수(Trainable Parameter)에 어떠한 영향을 미치는지를 조사한다. 개발자는 여러 계층에 걸쳐 기울기 크기(Gradient Magnitude)를 검사함으로써 학습 신호(Learning Signal)가 지나치게 약해지거나 강해지는 영역을 식별할 수 있다. 이러한 관찰은 기울기 소실(Vanishing Gradient), 기울기 폭발(Exploding Gradient), 비효율적인 특징 학습(Ineffective Feature Learning), 불안정한 최적화 동작(Unstable Optimization Behavior)을 조사할 때 유용하다.

현저성 맵(Saliency Map)은 입력 특징(Input Feature)에 대한 신경망 예측의 민감도(Sensitivity)를 조사하기 위한 기초적인 방법(Introductory Method)을 제공한다. 기울기 기반 현저성 맵(Gradient-Based Saliency Map)은 일반적으로 입력 이미지에 대한 선택된 출력 점수(Selected Output Score)의 미분값(Derivative)을 사용하여 계산된다. 큰 기울기 크기는 작은 변화만으로도 선택된 점수에 상당한 영향을 미칠 수 있는 입력 요소(Input Element)를 나타낸다. 그러나 이러한 민감도를 인과적 중요도(Causal Importance)로 자동 해석해서는 안 된다.

클래스 활성화 매핑(Class Activation Mapping, CAM)은 특정 분류 출력(Classification Output)과 관련된 공간 영역(Spatial Region)을 식별하기 위한 방법을 제공한다. 호환되는 아키텍처(Compatible Architecture)에서는 선형 분류기(Linear Classifier)의 클래스별 가중치(Class-Specific Weight)를 전역 평균 풀링(Global Average Pooling, GAP) 이전의 합성곱 특징 맵(Convolutional Feature Map)과 결합한다. 이렇게 생성된 활성화 맵(Activation Map)은 학습된 분류기 가중치(Learned Classifier Weight)에 따라 선택된 클래스 점수(Class Score)에 긍정적 또는 부정적으로 기여하는 영역을 강조한다.

기울기 가중 클래스 활성화 매핑(Gradient-Weighted Class Activation Mapping, Grad-CAM)은 이러한 일반적인 접근 방식을 더욱 광범위한 CNN 아키텍처로 확장한다. Grad-CAM은 선택된 출력 점수와 관련된 기울기(Gradient)를 사용하여 합성곱 특징 채널(Convolutional Feature Channel)의 중요도 가중치(Importance Weight)를 계산한다. 이러한 특징 맵의 가중 결합(Weighted Combination)에 일반적으로 ReLU를 적용하면 선택된 예측을 뒷받침하는 공간 영역을 강조하는 대략적인 위치 추정 맵(Coarse Localization Map)이 생성된다.

합성곱 계층의 선택은 활성화 기반 시각화 방법(Activation-Based Visualization Method)의 해석에 상당한 영향을 미친다. 초기 계층은 일반적으로 높은 공간 해상도를 유지하지만 상대적으로 덜 추상적인 의미 정보(Semantic Information)를 포함한다. 후기 계층(Later Layer)은 더욱 강한 클래스 관련 표현(Class-Related Representation)을 제공하는 경우가 많지만 공간 해상도는 낮다. 따라서 시각화 방법은 위치 추정의 세밀함(Localization Detail)과 선택된 특징 표현의 의미론적 관련성(Semantic Relevance) 사이에서 균형을 유지해야 한다.

CNN 시각화의 실용적인 구현(Practical Implementation)은 일반적으로 딥러닝 프레임워크(Deep Learning Framework)에서 제공하는 중간 활성화 추출 메커니즘(Intermediate Activation Extraction Mechanism)에 의존한다. PyTorch는 선택된 계층의 출력(Layer Output)을 수집하기 위한 순전파 훅(Forward Hook)을 지원하는 반면, TensorFlow와 Keras는 중간 출력 모델(Intermediate-Output Model)을 구성할 수 있도록 한다. 이러한 메커니즘은 원래 신경망 아키텍처(Original Network Architecture)나 예측 동작(Prediction Behavior)을 크게 변경하지 않으면서 개발자가 내부 표현(Internal Representation)을 검사할 수 있도록 한다.

시각화 절차(Visualization Procedure)는 텐서 차원(Tensor Dimension), 수치적 스케일링(Numerical Scaling), 기울기 추적(Gradient Tracking), 모델 실행 모드(Model Execution Mode)를 신중하게 관리해야 한다. 특징 텐서(Feature Tensor)는 채널 선택(Channel Selection), 차원 재배열(Dimension Rearrangement), 표시 가능한 형식(Display-Compatible Format)으로의 변환을 필요로 할 수 있다. 일관된 활성화 검사(Activation Inspection)를 위해서는 일반적으로 추론 모드(Inference Mode)가 적합하지만, 기울기 기반 시각화(Gradient-Based Visualization)는 신경망이 평가 모드(Evaluation Mode)에서 동작하는 경우에도 기울기 계산(Gradient Computation)이 활성화된 상태로 유지되어야 한다.

서로 다른 입력 샘플(Input Sample)에 대한 비교 시각화(Comparative Visualization)는 CNN이 관련 시각 구조에 일관되게 반응하는지를 보여줄 수 있다. 올바르게 분류된 이미지(Correctly Classified Image)와 잘못 분류된 이미지(Incorrectly Classified Image)를 조사하면 특징 활성화 패턴(Feature Activation Pattern)과 예측 민감도(Prediction Sensitivity)의 차이를 식별하는 데 도움이 된다. 이러한 비교는 배경 질감(Background Texture), 조명 조건(Lighting Condition), 이미지 인공물(Image Artifact), 또는 학습 데이터셋(Training Dataset) 내부의 기타 의도하지 않은 상관관계(Unintended Correlation)에 대한 과도한 의존성(Excessive Dependence)을 드러낼 수 있다.

시각화는 예측 신뢰성(Prediction Reliability)이 물리적으로 의미 있는 특징(Physically Meaningful Feature)의 인식에 의존하는 산업용 컴퓨터 비전 응용 분야(Industrial Computer Vision Application)에서 특히 중요하다. 검사 시스템(Inspection System)은 신경망의 반응이 실제 결함(Actual Defect), 구성 요소 경계(Component Boundary), 표면 불규칙성(Surface Irregularity), 관련 기하학적 구조(Geometric Structure)에 대응하는지를 결정하기 위해 분석될 수 있다. 그럼에도 불구하고 시각적으로 타당해 보이는 설명(Visually Plausible Explanation)은 정량적 평가(Quantitative Evaluation)와 통제된 검증 실험(Controlled Validation Experiment)을 통해 뒷받침되어야 한다.

궁극적으로 CNN 시각화는 수치적 연산(Numerical Computation)과 인간의 해석(Human Interpretation) 사이에 필수적인 연결 관계(Essential Connection)를 제공한다. 합성곱 필터, 특징 맵, 활성화 분포, 기울기, 클래스 관련 반응 맵(Class-Related Response Map)을 조사하는 것은 개발자가 신경망 전체에서 시각 정보가 어떻게 변환되는지를 이해하는 데 도움이 된다. 이러한 기초적인 기법(Foundational Technique)은 효과적인 디버깅(Debugging), 아키텍처 개선(Architectural Improvement), 모델 해석 가능성(Model Interpretability), 더욱 신뢰성 있는 컴퓨터 비전 시스템(Reliable Computer Vision System)의 개발을 지원한다.
