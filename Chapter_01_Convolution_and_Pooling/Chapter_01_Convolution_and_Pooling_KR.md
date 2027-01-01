**Volume 20. Convolutional Neural Networks**

# 01. Convolution and Pooling

## 01.00 Why CNNs for Images

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(Convolutional Neural Networks, CNNs)은 구조화된 공간적 관계(Spatial Relationships)를 가진 데이터, 특히 디지털 이미지(Digital Images)를 처리하도록 설계된 특수한 딥러닝 아키텍처(Deep Learning Architecture)이다. 입력 요소를 주로 개별적인 수치 변수(Numerical Variables)로 처리하는 일반적인 신경망과 달리, CNN은 시각 정보의 공간적 구조(Spatial Organization)를 명시적으로 활용한다. 이러한 아키텍처의 특성은 이미지에서 의미 있는 패턴(Patterns)을 추출하는 데 매우 효과적이다.

디지털 이미지(Digital Image)는 단순히 독립적인 픽셀 값(Pixel Values)의 집합이 아니다. 이미지는 인접한 픽셀들이 강한 통계적 관계(Statistical Relationships)와 의미적 관계(Semantic Relationships)를 나타내는 구조화된 표현(Structured Representation)이다. 에지(Edges), 텍스처(Textures), 윤곽선(Contours), 형상(Shapes), 객체 경계(Object Boundaries)는 이러한 관계로부터 형성된다. 따라서 효과적인 이미지 이해(Image Understanding)를 위해서는 공간적 구조를 보존하면서 의미 있는 지역적 패턴(Local Patterns)과 전역적 패턴(Global Patterns)을 식별할 수 있는 연산 메커니즘(Computational Mechanisms)이 필요하다.

다층 퍼셉트론(Multilayer Perceptrons, MLPs)과 같은 전통적인 완전 연결 신경망(Fully Connected Neural Networks)은 일반적으로 이미지를 일차원 벡터(One-Dimensional Vector)로 평탄화(Flattening)해야 한다. 평탄화는 픽셀의 수치적 값을 보존하지만, 입력 표현(Input Representation)에서 명시적인 이차원 구조(Two-Dimensional Organization)를 제거한다. 결과적으로 신경망은 아키텍처 설계에 직접 반영할 수 있는 공간적 관계를 독립적으로 학습해야 한다.

완전 연결 신경망(Fully Connected Neural Networks)의 또 다른 주요 한계는 학습 가능한 매개변수(Trainable Parameters)의 수가 급격하게 증가한다는 것이다. 예를 들어, 224 × 224 해상도의 RGB 이미지는 150,528개의 입력 값을 포함한다. 이러한 입력 값을 1,024개의 뉴런(Neurons)으로 구성된 은닉층(Hidden Layer)에 연결하려면 1억 5,400만 개 이상의 가중치(Weights)가 필요하다. 이처럼 거대한 매개변수 공간(Parameter Space)은 메모리 사용량(Memory Consumption), 연산 요구사항(Computational Requirements), 과적합(Overfitting)의 잠재적 위험을 증가시킨다.

CNN은 합성곱(Convolution)이라고 불리는 기본 연산을 통해 이러한 한계를 해결한다. 합성곱은 모든 입력 픽셀을 모든 뉴런에 연결하는 대신, 일반적으로 커널(Kernel) 또는 필터(Filter)라고 불리는 비교적 작은 학습 가능한 가중치 행렬(Trainable Weight Matrix)을 이미지의 지역적 영역(Localized Regions)에 적용한다. 동일한 커널이 서로 다른 공간적 위치(Spatial Positions)를 이동하면서 전체 입력 이미지에서 유사한 시각적 패턴(Visual Patterns)을 검출할 수 있도록 한다.

지역적 연결성(Local Connectivity)의 개념은 의미 있는 시각적 특징(Visual Features)의 상당 부분이 비교적 작은 이웃 영역(Neighborhood)에서 발생하기 때문에 특히 중요하다. 에지(Edge)는 인접한 픽셀 사이의 밝기(Intensity) 변화를 분석하여 식별할 수 있으며, 텍스처(Texture)는 반복적인 지역적 변화(Local Variations)를 통해 인식할 수 있다. CNN은 이러한 특성을 아키텍처에 직접 반영함으로써 가능한 모든 관계를 독립적으로 학습해야 하는 필요성을 감소시킨다.

매개변수 공유(Parameter Sharing)는 합성곱 아키텍처(Convolutional Architecture)의 또 다른 핵심 원리이다. 합성곱 필터(Convolutional Filter)는 여러 공간적 위치에서 동일한 학습 가능한 가중치(Trainable Weights)를 사용한다. 따라서 특정 영역에서 특정 에지 또는 텍스처를 인식하도록 학습된 필터는 다른 영역에서도 동일한 특징을 식별할 수 있다. 이러한 메커니즘은 전통적인 완전 연결 아키텍처와 비교하여 학습 가능한 매개변수의 수를 크게 감소시킨다.

예를 들어, 3 × 3의 공간적 크기(Spatial Dimensions)와 세 개의 입력 채널(Input Channels)을 가진 64개의 필터로 구성된 합성곱 계층(Convolutional Layer)은 편향(Biases)을 제외하면 단지 1,728개의 학습 가능한 가중치만 필요하다. 이러한 필터는 공간 해상도(Spatial Resolution)와 관계없이 전체 RGB 이미지에 적용될 수 있다. 이미지 크기가 증가하면 연산량(Computational Operations)은 증가하지만, 합성곱 가중치(Convolutional Weights)의 수는 입력 이미지의 높이와 너비에 영향을 받지 않는다.

서로 다른 공간적 위치에서 패턴을 인식하는 능력은 이동 등변성(Translation Equivariance)과 밀접하게 관련되어 있다. 이미지 내부에서 객체(Object)가 이동하면 적절한 경계 조건(Boundary Conditions)과 스트라이드(Stride) 조건에서 이에 대응하는 합성곱 응답(Convolutional Responses)도 일반적으로 유사한 방식으로 이동한다. 이러한 특성은 CNN이 이미지 전체에 일관된 인식 메커니즘(Recognition Mechanisms)을 적용하면서 특징의 위치 정보를 보존할 수 있도록 한다.

이동 등변성(Translation Equivariance)은 이동 불변성(Translation Invariance)과 구분되어야 한다. 등변성(Equivariance)은 입력이 공간적으로 변화할 때 특징 표현(Feature Representations)이 예측 가능한 방식으로 변화하는 것을 의미한다. 반면 불변성(Invariance)은 최종 표현(Final Representation)이나 예측(Prediction)이 상대적으로 변화하지 않는 것을 의미한다. CNN은 풀링(Pooling), 공간적 집계(Spatial Aggregation), 아키텍처 설계(Architectural Design), 적절한 학습 전략(Training Strategies)을 통해 근사적인 이동 불변성을 형성할 수 있다.

풀링 연산(Pooling Operations)은 지역적 공간 영역(Localized Spatial Regions) 내부의 정보를 요약함으로써 이러한 과정에 기여한다. 최대 풀링(Max Pooling)은 가장 강한 활성화 값(Activation)을 유지하는 반면, 평균 풀링(Average Pooling)은 정의된 이웃 영역 내의 평균 활성화 값(Mean Activation)을 계산한다. 이러한 연산은 공간적 차원(Spatial Dimensions)을 축소하고 후속 연산 요구사항을 감소시키며 작은 공간적 변화에 대한 허용성(Tolerance)을 향상시킬 수 있지만, 과도한 풀링은 중요한 세부 정보를 제거할 수 있다.

CNN의 가장 강력한 특성 중 하나는 계층적 특징 표현(Hierarchical Feature Representations)을 구성할 수 있는 능력이다. 초기 합성곱 계층(Early Convolutional Layers)은 일반적으로 에지(Edges), 색상 변화(Color Transitions), 단순한 텍스처(Simple Textures)와 같은 기초적인 시각적 패턴을 학습한다. 중간 계층(Intermediate Layers)은 이러한 기초 특징을 더욱 복잡한 구조로 결합하며, 심층 계층(Deeper Layers)은 객체 구성 요소(Object Components)와 작업 특화 의미적 개념(Task-Specific Semantic Concepts)에 관련된 표현을 형성할 수 있다.

계층적 특징 학습(Hierarchical Feature Learning)은 시각 정보의 구성적 특성(Compositional Nature)을 반영한다. 복잡한 객체는 일반적으로 더 작은 구성 요소들의 조합으로 설명할 수 있으며, 이러한 구성 요소는 다시 단순한 기하학적 패턴(Geometric Patterns)과 텍스처 패턴(Textural Patterns)으로 구성된다. CNN은 원시 픽셀 측정값(Raw Pixel Measurements)을 점진적으로 더욱 추상적인 표현(Abstract Representations)으로 변환하여 연속적인 연산 단계(Computational Stages)를 통해 복잡한 시각 인식 작업(Visual Recognition Tasks)을 수행할 수 있도록 한다.

수용 영역(Receptive Field)은 신경망 내부의 특정 활성화 값에 영향을 미칠 수 있는 입력 이미지의 영역을 결정한다. 초기 합성곱 계층에서 수용 영역은 일반적으로 작으며 지역적 정보(Local Information)를 포착한다. 추가적인 합성곱 계층이 도입됨에 따라 이론적 수용 영역(Theoretical Receptive Field)은 확장되며, 이를 통해 심층 뉴런(Deeper Neurons)은 원본 이미지의 점진적으로 더 넓은 영역에서 정보를 통합할 수 있다.

특징 맵(Feature Maps)은 CNN이 추출된 시각 정보를 구성하는 중간 표현(Intermediate Representations)을 제공한다. 합성곱 계층의 각 출력 채널(Output Channel)은 공간적 위치에 분포된 학습된 필터 응답(Learned Filter Response)에 해당한다. 여러 특징 맵은 신경망이 서로 다른 시각적 특성(Visual Characteristics)을 동시에 표현할 수 있도록 하며, 원본 픽셀 표현(Original Pixel Representation)보다 더욱 풍부한 다차원적 표현(Multidimensional Representation)을 생성한다.

CNN이 광범위하게 도입되기 이전의 고전적 컴퓨터 비전(Classical Computer Vision) 시스템은 수작업 특징 추출 기법(Handcrafted Feature Extraction Methods)에 크게 의존하였다. 소벨 에지 검출(Sobel Edge Detection), 가보르 필터링(Gabor Filtering), 방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG), 지역 이진 패턴(Local Binary Patterns, LBP), 크기 불변 특징 변환(Scale-Invariant Feature Transform, SIFT)과 같은 기법은 수학적으로 정의된 변환(Mathematically Defined Transformations)을 사용하여 특정 시각적 특성을 포착하도록 설계되었다.

CNN은 필터와 특징 표현을 학습 데이터(Training Data)로부터 직접 학습할 수 있도록 함으로써 이러한 전통적인 접근법을 확장한다. 개발자는 어떤 시각적 특성이 가장 중요한지를 수동으로 결정하는 대신 신경망 아키텍처(Network Architecture)와 최적화 목적함수(Optimization Objective)를 정의한다. 학습(Training)을 통해 신경망은 목표 작업(Target Task)의 성능 향상에 기여하는 특징을 추출하도록 내부 매개변수(Internal Parameters)를 조정한다.

이러한 과정은 특징 추출(Feature Extraction)과 예측(Prediction)을 통합된 연산 프레임워크(Unified Computational Framework) 내부에서 공동으로 최적화할 수 있기 때문에 일반적으로 종단 간 학습(End-to-End Learning)이라고 불린다. 역전파(Backpropagation) 과정에서 예측 오차(Prediction Errors)는 연속적인 신경망 계층을 통해 전파되는 기울기(Gradients)를 생성한다. 이러한 기울기는 합성곱 필터의 조정을 유도하여 시각적 표현이 목표 응용 분야에 점진적으로 특화되도록 한다.

그럼에도 불구하고 학습된 특징(Learned Features)이 고전적 컴퓨터 비전의 가치를 완전히 제거하는 것은 아니다. 수작업 특징(Handcrafted Features)은 학습 데이터가 제한적이거나 연산 자원(Computational Resources)이 부족하거나 물리적 해석 가능성(Physical Interpretability)이 요구되는 경우 여전히 유용하다. 하이브리드 아키텍처(Hybrid Architectures)는 고전적 필터링(Classical Filtering), 색 공간 변환(Color Space Transformations), 통계적 기술자(Statistical Descriptors), 학습된 합성곱 특징(Learned Convolutional Features)을 결합하여 특수한 환경에서 강건성(Robustness)을 향상시킬 수 있다.

CNN은 입력 이미지에 하나 이상의 의미적 레이블(Semantic Labels)을 할당하는 것을 목적으로 하는 이미지 분류(Image Classification)에서 특히 효과적이다. 합성곱 아키텍처는 공간적 특징(Spatial Features)을 점진적으로 추출하고 집계함으로써 시각적으로 복잡한 범주(Visually Complex Categories)를 구분할 수 있다. 대표적인 응용 분야에는 손글씨 문자 인식(Handwritten Character Recognition), 제품 분류(Product Classification), 의료 영상 분석(Medical Image Analysis), 산업 품질 평가(Industrial Quality Assessment)가 포함된다.

객체 검출(Object Detection)에서 CNN은 개별 객체의 의미적 범주(Semantic Category)와 공간적 위치(Spatial Location)를 모두 식별해야 한다. 합성곱 특징 맵(Convolutional Feature Maps)은 경계 상자(Bounding Boxes)와 분류 확률(Classification Probabilities)을 추정하는 데 활용할 수 있는 공간적 정보를 보존한다. 이러한 능력은 CNN 기반 백본(CNN-Based Backbones)이 Faster R-CNN, SSD, RetinaNet 및 YOLO 계열의 여러 모델과 같은 검출 아키텍처(Detection Architectures)의 중요한 구성 요소가 되도록 한다.

이미지 분할(Image Segmentation)은 픽셀 수준(Pixel Level)에서 예측이 생성되기 때문에 공간적 정보에 대한 더욱 세밀한 이해를 요구한다. CNN 기반 분할 아키텍처(CNN-Based Segmentation Architectures)는 의미적 특징 추출(Semantic Feature Extraction)과 공간 해상도를 보존하거나 복원하는 메커니즘을 결합한다. 완전 합성곱 신경망(Fully Convolutional Networks, FCNs), U-Net, DeepLab과 같은 신경망은 합성곱 표현(Convolutional Representations)이 밀집 시각 예측(Dense Visual Prediction)을 어떻게 지원하는지를 보여준다.

CNN의 연산 구조(Computational Structure)는 병렬 처리 하드웨어(Parallel Processing Hardware)에도 매우 적합하다. 합성곱은 공간적 위치와 채널에 걸쳐 반복적인 수치 연산(Numerical Operations)을 수행하며, 이러한 연산은 그래픽 처리 장치(Graphics Processing Units, GPUs), 텐서 처리 장치(Tensor Processing Units, TPUs), 특수 AI 가속기(Specialized AI Accelerators)를 사용하여 효율적으로 실행할 수 있다. 최적화된 구현(Optimized Implementations)은 대규모 합성곱 신경망 학습(Large-Scale Convolutional Training)과 실시간 추론(Real-Time Inference)을 더욱 실용적으로 만들었다.

효율적인 합성곱 아키텍처(Efficient Convolutional Architectures)는 이러한 장점을 임베디드 시스템(Embedded Systems)과 엣지 AI(Edge AI) 응용 분야로 더욱 확장한다. 깊이별 분리 합성곱(Depthwise Separable Convolution), 그룹 합성곱(Grouped Convolution), 채널 축소(Channel Reduction), 가지치기(Pruning), 양자화(Quantization)와 같은 기법은 연산 복잡도(Computational Complexity)와 메모리 요구사항(Memory Requirements)을 감소시킬 수 있다. 이러한 방법은 모바일 장치(Mobile Devices), 산업용 제어기(Industrial Controllers), 자율 로봇(Autonomous Robots), 지능형 카메라 시스템(Intelligent Camera Systems)에서 시각 지능(Visual Intelligence)이 작동할 수 있도록 한다.

산업 환경(Industrial Environments)에서 CNN은 제조 결함(Manufacturing Defects)을 인식하고, 제품 표면(Product Surfaces)을 검사하며, 조립 상태(Assembly Conditions)를 분류하고, 시각적 관측(Visual Observations)으로부터 객체의 속성(Object Properties)을 추정할 수 있다. 복잡한 패턴을 학습하는 이러한 능력은 형상(Shape), 텍스처(Texture), 방향(Orientation), 조명(Illumination), 재료의 외관(Material Appearance) 변화로 인해 기존의 규칙 기반 검사(Rule-Based Inspection)가 어려워지는 상황에서 특히 유용하다.

로보틱스(Robotics)와 자율 시스템(Autonomous Systems) 역시 합성곱 특징 추출(Convolutional Feature Extraction)의 이점을 활용한다. 카메라 이미지(Camera Images)는 장애물(Obstacles), 주변 객체(Surrounding Objects), 환경 구조(Environmental Structures), 운용 조건(Operational Conditions)에 대한 필수적인 정보를 제공한다. CNN 기반 인지 모듈(CNN-Based Perception Modules)은 이러한 시각적 측정값(Visual Measurements)을 구조화된 표현으로 변환하여 위치 추정(Localization), 항법(Navigation), 조작(Manipulation), 추적(Tracking), 상위 수준 의사결정 과정(Higher-Level Decision-Making Processes)을 지원할 수 있다.

이러한 장점에도 불구하고 CNN은 몇 가지 중요한 한계를 가지고 있다. 표준 합성곱 연산(Standard Convolutional Operations)은 지역적 공간 관계를 강조하기 때문에 장거리 의존성(Long-Range Dependencies)을 효율적으로 포착하기 어려울 수 있다. 또한 CNN은 임의의 회전(Arbitrary Rotations), 크기 변화(Scale Changes), 원근 변환(Perspective Transformations)에 대해 본질적인 불변성을 가지지 않는다. 이러한 문제를 해결하기 위해서는 데이터 증강(Data Augmentation), 특수 합성곱 연산(Specialized Convolutional Operations), 어텐션 메커니즘(Attention Mechanisms), 대안적 아키텍처(Alternative Architectures)가 필요할 수 있다.

비전 트랜스포머(Vision Transformers, ViTs)는 어텐션 메커니즘을 사용하여 공간적 영역 사이의 관계를 모델링하는 대안적 접근법을 제공한다. CNN이 지역성(Locality)과 매개변수 공유를 아키텍처의 귀납적 편향(Architectural Inductive Biases)으로 반영하는 반면, 트랜스포머(Transformers)는 서로 멀리 떨어진 이미지 영역 사이의 상호작용(Interactions)을 더욱 직접적으로 형성할 수 있다. 현대적인 시각 아키텍처(Modern Visual Architectures)는 지역적 특징 추출(Local Feature Extraction)과 전역적 문맥 이해(Global Contextual Understanding) 사이의 균형을 확보하기 위해 합성곱과 어텐션을 결합하는 방식을 점차 탐구하고 있다.

CNN의 적합성은 궁극적으로 연산 구조와 시각 데이터의 통계적 특성(Statistical Properties) 사이의 정합성(Alignment)에서 비롯된다. 지역적 연결성(Local Connectivity), 매개변수 공유(Parameter Sharing), 계층적 표현 학습(Hierarchical Representation Learning), 공간적 집계(Spatial Aggregation)는 효율적인 이미지 이해를 위한 실용적인 기반을 제공한다. 이러한 원리는 고전적 아키텍처(Classical Architectures), 현대적 합성곱 백본(Modern Convolutional Backbones), 하이브리드 시각 지능 시스템(Hybrid Visual Intelligence Systems) 전반에서 여전히 중요한 의미를 가진다.

CNN이 이미지에 효과적인 이유를 이해하는 것은 이미지 텐서 표현(Image Tensor Representations), 합성곱 연산(Convolution Operations), 커널(Kernels), 필터(Filters), 스트라이드(Strides), 패딩(Padding), 풀링(Pooling), 수용 영역(Receptive Fields), 특징 맵(Feature Maps), 채널(Channels)을 학습하기 위한 개념적 기반(Conceptual Foundation)을 확립한다. 이러한 개념들은 원시 시각 측정값(Raw Visual Measurements)이 점차 고도화되는 컴퓨터 비전 응용 분야(Computer Vision Applications)를 지원하는 의미 있는 연산적 표현(Computational Representations)으로 어떻게 변환되는지를 종합적으로 설명한다.

## 01.01 Image Tensor Representation [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

이미지 텐서 표현(Image Tensor Representation)은 디지털 이미지(Digital Images)가 합성곱 신경망(Convolutional Neural Networks, CNNs) 내부에서 구성되고 처리되는 기본적인 메커니즘(Mechanism)이다. 인간은 이미지를 객체(Objects), 색상(Colors), 텍스처(Textures), 공간적 관계(Spatial Relationships)를 포함하는 연속적인 시각적 장면(Continuous Visual Scenes)으로 인식하지만, 컴퓨터는 이미지를 이산적인 수치 구조(Discrete Numerical Structures)로 표현한다. 이러한 구조는 효과적인 연산 분석(Computational Analysis)을 지원하기 위해 공간적 구조(Spatial Organization)와 채널 정보(Channel Information)를 보존해야 한다.

디지털 이미지(Digital Image)는 픽셀(Pixel)이라고 불리는 개별 요소로 구성된 이차원 격자(Two-Dimensional Grid)로 이루어진다. 각 픽셀은 특정 공간적 위치(Spatial Location)에서 측정된 시각 정보(Visual Information)를 나타낸다. 수평 차원(Horizontal Dimension)은 이미지의 너비(Width)에 해당하며, 수직 차원(Vertical Dimension)은 이미지의 높이(Height)에 해당한다. 영상 시스템(Imaging System)에 따라 각 픽셀은 단일 밝기 값(Intensity Value) 또는 서로 다른 스펙트럼 채널(Spectral Channels)에 해당하는 여러 측정값을 포함할 수 있다.

수학적 관점에서 회색조 이미지(Grayscale Image)는 H × W 차원을 가진 이차원 행렬(Two-Dimensional Matrix)로 표현할 수 있으며, H는 이미지 높이(Image Height), W는 이미지 너비(Image Width)를 나타낸다. 각 행렬 요소(Matrix Element)는 특정 픽셀의 밝기(Intensity)에 해당한다. 일반적인 8비트 회색조 이미지(8-bit Grayscale Image)에서 밝기 값은 0부터 255까지의 범위를 가지며, 0은 검은색(Black), 255는 흰색(White), 중간값은 서로 다른 회색 음영(Shades of Gray)을 나타낸다.

컬러 이미지(Color Image)는 여러 시각 정보 채널을 표현하기 위해 추가적인 차원(Additional Dimensions)을 필요로 한다. 가장 일반적인 표현 방식은 적색(Red), 녹색(Green), 청색(Blue) 채널로 구성된 RGB 색상 모델(RGB Color Model)이다. 따라서 높이 H와 너비 W를 가진 RGB 이미지는 H × W × 3 차원의 삼차원 텐서(Three-Dimensional Tensor)로 표현할 수 있다. 각 공간적 위치에는 해당 색상 성분(Color Components)을 설명하는 세 개의 수치 값(Numerical Values)이 포함된다.

텐서(Tensor)는 스칼라(Scalar), 벡터(Vector), 행렬(Matrix)의 개념을 일반화한 다차원 수치 배열(Multidimensional Numerical Array)이다. 스칼라는 0차원 텐서(Zero-Dimensional Tensor), 벡터는 일차원 텐서(One-Dimensional Tensor), 행렬은 이차원 텐서(Two-Dimensional Tensor)이다. RGB 이미지는 두 개의 공간적 차원(Spatial Dimensions)과 하나의 채널 차원(Channel Dimension)을 포함하기 때문에 일반적으로 삼차원 텐서로 표현된다. 고차원 텐서(Higher-Dimensional Tensors)는 이미지의 집합이나 더욱 복잡한 시각 데이터를 표현할 수 있다.

채널 차원(Channel Dimension)은 이미지 표현(Image Representation)에서 특히 중요한 역할을 수행한다. RGB 이미지는 세 개의 채널을 포함하지만, 회색조 이미지는 일반적으로 하나의 채널을 포함하며, 다중분광 이미지(Multispectral Images)는 여러 추가적인 채널을 포함할 수 있다. 이러한 채널은 적외선 측정값(Infrared Measurements), 깊이 정보(Depth Information), 열복사(Thermal Radiation) 또는 기타 물리적 속성(Physical Properties)을 나타낼 수 있다. CNN은 이러한 측정값을 다차원 입력 텐서(Multidimensional Input Tensor)의 구성 요소로 처리함으로써 통합할 수 있다.

이미지 텐서(Image Tensor)는 서로 다른 차원 배열 규약(Dimension Ordering Conventions)에 따라 구성될 수 있다. 채널 후위 형식(Channels-Last Format)은 이미지를 H × W × C 배열로 표현하며, 여기서 C는 채널의 수(Number of Channels)를 나타낸다. 채널 선두 형식(Channels-First Format)은 C × H × W 배열을 사용한다. 두 규약은 동일한 수치 정보를 포함하지만, 차원의 배열 순서에 따라 딥러닝 프레임워크(Deep Learning Frameworks)와 연산자(Computational Operators)가 텐서를 해석하는 방식이 달라진다.

TensorFlow와 Keras는 일반적으로 채널 후위 규약(Channels-Last Convention)을 사용하지만, PyTorch의 합성곱 계층(Convolutional Layers)은 일반적으로 채널 선두 규약(Channels-First Convention)을 요구한다. 예를 들어, 224 × 224 해상도의 RGB 이미지는 TensorFlow에서 224 × 224 × 3 형태의 텐서로 표현되거나 PyTorch에서 3 × 224 × 224 형태로 표현될 수 있다. 잘못 배열된 텐서는 호환되지 않는 연산(Incompatible Operations)이나 의도하지 않은 연산 결과(Unintended Computational Results)를 발생시킬 수 있으므로 올바른 차원 배열이 필수적이다.

신경망 학습(Neural Network Training) 과정에서는 배치 처리(Batch Processing)라고 불리는 기법을 통해 여러 이미지를 동시에 처리하는 경우가 많다. 배치(Batch)는 독립적인 샘플(Independent Samples)의 수를 나타내는 추가적인 텐서 차원(Tensor Dimension)을 도입한다. 따라서 RGB 이미지의 집합은 일반적으로 사차원 텐서(Four-Dimensional Tensor)로 표현된다. 배치 차원(Batch Dimension)은 병렬 연산(Parallel Computation)을 가능하게 하며, 최적화 과정(Optimization Process)에서 효율적인 기울기 추정(Gradient Estimation)을 지원한다.

대표적인 두 가지 배치 텐서 형식(Batch Tensor Formats)은 NHWC와 NCHW이다. 이러한 규약에서 N은 배치 크기(Batch Size), H는 이미지 높이(Image Height), W는 이미지 너비(Image Width), C는 채널의 수(Number of Channels)를 나타낸다. 따라서 224 × 224 해상도의 RGB 이미지 32개를 포함하는 배치는 NHWC 형식에서 32 × 224 × 224 × 3으로 표현하거나 NCHW 형식에서 32 × 3 × 224 × 224로 표현할 수 있다.

이미지 텐서의 수치 데이터 유형(Numerical Data Type)은 픽셀 값(Pixel Values)이 저장되고 처리되는 방식을 결정한다. 원시 디지털 이미지(Raw Digital Images)는 일반적으로 uint8이라고 불리는 부호 없는 8비트 정수(Unsigned 8-bit Integer)를 사용하여 표현된다. 그러나 신경망 연산(Neural Network Computations)은 일반적으로 float32, float16 또는 bfloat16과 같은 부동소수점 표현(Floating-Point Representations)을 필요로 한다. 부동소수점 텐서(Floating-Point Tensors)는 소수 값(Fractional Values), 기울기 기반 최적화(Gradient-Based Optimization), 딥러닝 연산에 필요한 수치 변환(Numerical Transformations)을 지원한다.

이미지 텐서를 정수 표현(Integer Representation)에서 부동소수점 표현(Floating-Point Representation)으로 변환하는 과정에는 일반적으로 수치 스케일링(Numerical Scaling)이 수반된다. 대표적인 전처리 연산(Preprocessing Operation)은 각각의 8비트 픽셀 값을 255로 나누어 기존의 0\\\~255 밝기 범위(Intensity Range)를 0\\\~1 범위로 변환하는 것이다. 이러한 변환은 입력 값(Input Values)의 크기를 감소시키고 후속 신경망 연산(Subsequent Neural Network Computations)을 위해 더욱 일관된 수치 범위(Numerical Range)를 제공한다.

정규화(Normalization)는 이미지 텐서에 적용되는 또 다른 중요한 전처리 기법(Preprocessing Technique)이다. 일반적으로 사용되는 접근법은 각 채널에서 사전에 정의된 평균값(Mean Value)을 빼고 그 결과를 표준편차(Standard Deviation)로 나누는 것이다. 채널별 정규화(Channel-Wise Normalization)는 일관된 입력 분포(Input Distributions)를 형성하는 데 도움을 주며, 학습 과정에서 수치적 조건(Numerical Conditioning)을 개선할 수 있다. 사전 학습된 CNN(Pretrained CNNs)은 일반적으로 최초 학습 과정에서 사용된 것과 일치하는 정규화 매개변수(Normalization Parameters)를 필요로 한다.

이미지 크기 조정(Image Resizing)은 신경망 아키텍처(Neural Network Architectures)와 배치 처리 파이프라인(Batch Processing Pipelines)이 일관된 공간적 차원을 요구할 수 있기 때문에 자주 수행된다. 크기 조정은 최근접 이웃 보간(Nearest-Neighbor Interpolation), 쌍선형 보간(Bilinear Interpolation), 쌍삼차 보간(Bicubic Interpolation)과 같은 보간 기법(Interpolation Methods)을 사용하여 이미지의 원래 높이와 너비를 지정된 해상도(Resolution)로 변환한다. 선택된 보간 기법은 결과 텐서 내부의 에지(Edges), 텍스처(Textures), 기타 공간적 특성(Spatial Characteristics)의 보존에 영향을 미친다.

공간적 변환(Spatial Transformations)은 이미지 차원의 변경이 시각적 특징(Visual Features) 사이의 기하학적 관계(Geometric Relationships)를 변화시킬 수 있기 때문에 신중하게 적용해야 한다. 이미지를 고정된 해상도(Fixed Resolution)로 직접 조정하면 원래의 종횡비(Aspect Ratio)가 왜곡될 수 있다. 대안적인 기법으로는 자르기(Cropping), 패딩(Padding), 종횡비 유지 크기 조정(Aspect-Ratio-Preserving Resizing)이 있다. 이러한 방법은 기하학적 정확성(Geometric Accuracy)이 예측 품질(Prediction Quality)에 영향을 미치는 객체 검출(Object Detection)과 산업 검사(Industrial Inspection)에서 특히 중요하다.

이미지 텐서 표현은 합성곱 처리(Convolutional Processing)의 기반도 확립한다. 합성곱 필터(Convolutional Filter)는 입력 채널(Input Channels) 전반의 정보를 통합하면서 지역적 공간 영역(Localized Spatial Regions)에 대해 연산을 수행한다. 예를 들어, RGB 이미지에 적용되는 표준 3 × 3 합성곱 필터는 3 × 3 × 3개의 학습 가능한 가중치(Trainable Weights)를 포함한다. 이러한 가중치는 공간적 이웃 영역(Spatial Neighborhoods)과 적색, 녹색, 청색 채널 사이의 관계를 공동으로 분석한다.

여러 합성곱 필터(Multiple Convolutional Filters)가 입력 텐서(Input Tensor)에 적용되면 각 필터는 이에 대응하는 출력 특징 맵(Output Feature Map)을 생성한다. 따라서 출력 채널(Output Channels)의 수는 원본 이미지 채널(Original Image Channels)의 수가 아니라 필터의 수(Number of Filters)에 의해 결정된다. 세 개의 입력 채널을 포함하는 RGB 이미지는 연속적인 합성곱 계층(Successive Convolutional Layers)을 통해 32개, 64개 또는 수백 개의 학습된 채널(Learned Channels)을 포함하는 특징 텐서(Feature Tensor)로 변환될 수 있다.

일반적으로 물리적으로 측정 가능한 물리량(Physically Measurable Quantities)에 해당하는 원본 이미지 채널과 달리, 학습된 특징 채널(Learned Feature Channels)은 학습 과정에서 발견된 패턴(Patterns)에 대한 연산적 응답(Computational Responses)을 나타낸다. 개별 채널은 특정 에지, 텍스처, 형상(Shapes) 또는 시각적 특성의 조합에 강하게 반응할 수 있다. 정보가 CNN의 더욱 깊은 계층(Deeper Layers)을 통해 전파됨에 따라 특징 텐서는 점차 추상적이고 작업에 특화된 시각 정보(Task-Specific Visual Information)를 표현한다.

텐서 표현(Tensor Representation)은 메모리 사용량(Memory Consumption)과 연산 효율성(Computational Efficiency)에도 밀접하게 관련되어 있다. 224 × 224 × 3 차원을 가진 단일 RGB 이미지는 150,528개의 수치 요소(Numerical Elements)를 포함한다. float32를 사용하여 저장하는 경우 각 요소는 4바이트(Bytes)를 필요로 하므로 약 0.60메가바이트(Megabytes)의 메모리가 사용된다. 이러한 이미지 32개를 포함하는 배치는 입력 텐서만으로 약 19.27메가바이트의 메모리를 필요로 한다.

실제 CNN 학습은 중간 특징 맵(Intermediate Feature Maps), 모델 매개변수(Model Parameters), 기울기(Gradients), 최적화 알고리즘 상태(Optimizer States)도 저장해야 하므로 원본 입력 텐서보다 훨씬 많은 메모리를 필요로 한다. 이미지 해상도(Image Resolution), 배치 크기(Batch Size), 채널 수(Channel Count)를 증가시키면 메모리 요구사항(Memory Requirements)이 크게 증가할 수 있다. 따라서 제한된 GPU 메모리(GPU Memory) 또는 임베디드 연산 자원(Embedded Computing Resources)을 가진 하드웨어를 위한 CNN 아키텍처를 설계할 때 텐서 차원을 이해하는 것이 필수적이다.

이미지 텐서 표현은 채널 확장(Channel Expansion)을 통해 기존의 RGB 측정값을 넘어 확장될 수 있다. 추가적인 채널은 기울기 크기(Gradient Magnitude), 에지 응답(Edge Responses), 텍스처 기술자(Texture Descriptors), 대안적 색 공간 성분(Alternative Color Space Components), 주파수 영역 특징(Frequency-Domain Features)을 포함할 수 있다. 수작업 특징(Handcrafted Features)을 원본 이미지 채널과 결합하면 특수한 컴퓨터 비전 응용 분야(Specialized Computer Vision Applications)에서 유용하게 활용될 수 있는 보조 정보(Supplementary Information)를 CNN에 제공할 수 있다.

멀티모달 이미지 텐서(Multimodal Image Tensors)는 서로 다른 센싱 기술(Sensing Technologies)에서 획득한 측정값을 통합함으로써 이러한 개념을 더욱 확장한다. RGB 이미지는 깊이 맵(Depth Maps), 열화상 이미지(Thermal Images), 근적외선 측정값(Near-Infrared Measurements), 다중분광 관측값(Multispectral Observations)과 결합될 수 있다. 이러한 통합은 서로 대응하는 텐서 요소(Tensor Elements)가 일관된 물리적 위치(Physical Locations)를 설명하도록 적절한 공간적 정렬(Spatial Alignment), 보정(Calibration), 수치 스케일링(Numerical Scaling), 해상도 일치(Resolution Matching)를 필요로 한다.

데이터 증강(Data Augmentation)은 학습 과정에서 제어된 변형(Controlled Variations)을 도입하기 위해 이미지 텐서에 직접 적용된다. 대표적인 변환에는 수평 반전(Horizontal Flipping), 회전(Rotation), 자르기(Cropping), 밝기 조정(Brightness Adjustment), 대비 변경(Contrast Modification), 무작위 크기 조정(Random Scaling)이 포함된다. 이러한 연산은 관련된 의미적 정보(Semantic Information)를 보존하면서 CNN이 다양한 시각적 조건(Visual Conditions)에 노출되도록 한다. 객체 검출 및 이미지 분할 작업에서는 이에 대응하는 주석 데이터(Annotations)에도 호환되는 공간적 변환을 적용해야 한다.

텐서 형태 변경(Tensor Reshaping)과 차원 순열(Dimension Permutation)의 차이는 실제 CNN 구현(Practical CNN Implementation)에서 중요하다. 형태 변경(Reshaping)은 텐서 요소의 논리적 순서(Logical Element Sequence)를 유지하면서 텐서의 차원 구조(Dimensional Structure)를 변경한다. 차원 순열(Dimension Permutation)은 텐서 축(Tensor Axes)을 명시적으로 재배열한다. 이미지를 HWC 형식에서 CHW 형식으로 변환하려면 공간적 위치와 채널 사이의 관계가 그대로 유지되어야 하므로 단순한 형태 변경이 아니라 축 순열(Axis Permutation)을 수행해야 한다.

신뢰할 수 있는 이미지 텐서 처리(Reliable Image Tensor Processing)를 위해서는 텐서 형태(Tensor Shapes), 채널 배열(Channel Ordering), 수치 범위(Numerical Ranges), 데이터 유형(Data Types)에 대한 체계적인 검증(Systematic Validation)이 필요하다. 대표적인 구현 오류(Implementation Errors)에는 RGB와 BGR 채널 배열의 혼동, 정규화 누락, 잘못된 배치 차원의 도입, 호환되지 않는 공간적 변환의 적용 등이 포함된다. 이러한 오류는 항상 즉각적인 예외(Exceptions)를 발생시키는 것은 아니지만, 모델 학습(Model Training)과 추론 성능(Inference Performance)을 크게 저하시킬 수 있다.

궁극적으로 이미지 텐서 표현(Image Tensor Representation)은 원시 시각 측정값(Raw Visual Measurements)과 합성곱 신경망 연산(Convolutional Neural Computation) 사이의 필수적인 인터페이스(Interface)를 제공한다. 공간적 차원(Spatial Dimensions)은 이미지의 기하학적 구조(Geometric Organization)를 보존하고, 채널 차원(Channel Dimensions)은 물리적 측정값 또는 학습된 특징을 설명하며, 배치 차원(Batch Dimensions)은 병렬 처리를 지원한다. 이러한 구조를 이해하는 것은 CNN 아키텍처 내부의 합성곱 연산(Convolution Operations), 커널(Kernels), 스트라이드(Strides), 패딩(Padding), 풀링(Pooling), 수용 영역(Receptive Fields), 특징 맵 변환(Feature Map Transformations)을 학습하기 위한 기반을 확립한다.

## 01.02 Convolution Operation

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 연산(Convolution Operation)은 합성곱 신경망(Convolutional Neural Networks, CNNs)의 기본적인 연산 메커니즘(Computational Mechanism)이다. 합성곱 연산은 입력 텐서(Input Tensor)의 지역적 영역(Localized Regions)에 일련의 수치 가중치(Numerical Weights)를 적용하여 입력 데이터를 구조화된 특징 표현(Structured Feature Representations)으로 변환한다. 이미지 처리(Image Processing)에서 합성곱은 공간적 구조(Spatial Organization)를 보존하면서 에지(Edges), 텍스처(Textures), 윤곽선(Contours), 기하학적 구조(Geometric Structures)와 같은 공간적 패턴(Spatial Patterns)을 식별할 수 있도록 한다.

합성곱(Convolution)의 수학적 개념은 신호 처리(Signal Processing)에서 유래하였으며, 하나의 함수(Function)가 다른 함수를 어떻게 변형하거나 상호작용하는지를 설명한다. 연속 시스템(Continuous Systems)에서 합성곱은 두 함수 중 하나를 이동(Shifting)하고 반전(Reversing)한 후 두 함수의 곱을 적분(Integration)하는 과정을 포함한다. 디지털 이미지 처리(Digital Image Processing)에서는 이러한 연속적 수식(Continuous Formulation)이 공간적 격자(Spatial Grid) 내부에 배열된 수치 값에 대한 이산적 합산(Discrete Summation)으로 대체된다.

이차원 합성곱(Two-Dimensional Convolution)은 커널(Kernel) 또는 필터(Filter)라고 불리는 비교적 작은 수치 행렬(Numerical Matrix)을 사용하여 입력 이미지(Input Image)에 대한 연산을 수행한다. 커널은 입력 이미지의 지역적 영역 위에 배치되며, 서로 대응하는 입력 값(Input Values)과 커널 가중치(Kernel Weights)가 곱해진다. 이렇게 계산된 곱셈 결과를 합산하여 단일 출력 값(Output Value)을 생성한다. 이러한 절차는 서로 다른 공간적 위치(Spatial Positions)에서 반복되어 출력 특징 맵(Output Feature Map)을 구성한다.

딥러닝 프레임워크(Deep Learning Frameworks)는 일반적으로 이러한 연산을 합성곱이라고 설명하지만, 대부분의 CNN 구현(CNN Implementations)은 실제로 교차 상관(Cross-Correlation)을 수행한다. 수학적 합성곱(Mathematical Convolution)은 곱셈을 수행하기 전에 커널을 공간적 차원(Spatial Dimensions)을 따라 반전해야 하지만, 교차 상관은 커널을 반전하지 않고 그대로 적용한다. CNN 필터는 학습 과정에서 학습되기 때문에 이러한 차이는 일반적으로 표현 능력(Representational Capabilities)을 감소시키지 않는다.

이차원 행렬(Two-Dimensional Matrix)로 표현된 회색조 입력 이미지(Grayscale Input Image)와 3 × 3 차원의 합성곱 커널(Convolutional Kernel)을 고려할 수 있다. 각 공간적 위치에서 커널은 서로 인접한 아홉 개의 입력 픽셀(Input Pixels)을 포함한다. 각 픽셀 값(Pixel Value)은 이에 대응하는 커널 가중치와 곱해지며, 아홉 개의 곱셈 결과가 합산된다. 이후 선택적인 편향 항(Bias Term)을 추가하여 해당 공간적 위치에 대응하는 수치적 응답(Numerical Response)을 생성한다.

예를 들어, 한쪽에는 양의 가중치(Positive Weights)를 포함하고 반대쪽에는 음의 가중치(Negative Weights)를 포함하는 커널은 급격한 밝기 변화(Intensity Changes)에 강하게 반응할 수 있다. 이러한 커널을 수직 경계(Vertical Boundary)를 포함하는 이미지에 적용하면 밝기 변화의 방향(Direction of Intensity Transition)에 따라 큰 양의 응답(Positive Response) 또는 음의 응답(Negative Response)을 생성할 수 있다. 커널 가중치의 합이 0인 경우 상대적으로 균일한 영역(Uniform Regions)은 일반적으로 더 작은 응답을 생성한다.

따라서 합성곱 연산은 원시 픽셀 밝기 값(Raw Pixel Intensities)을 특정 시각적 특성(Visual Characteristics)에 대응하는 응답(Responses)으로 변환하는 메커니즘을 제공한다. 서로 다른 커널 구성(Kernel Configurations)은 이미지의 서로 다른 속성(Properties)을 강조할 수 있다. 일부 커널은 수평 에지(Horizontal Edges)에 반응하고, 다른 커널은 수직 구조(Vertical Structures)를 검출하며, 추가적인 커널은 텍스처(Textures), 모서리(Corners), 색상(Color)과 밝기(Brightness)의 지역적 변화(Local Variations)를 강조할 수 있다.

고전적 컴퓨터 비전(Classical Computer Vision)에서 합성곱 커널은 수학적 원리(Mathematical Principles)에 따라 수동으로 정의되는 경우가 많다. 대표적인 예로는 가우시안 평활화 필터(Gaussian Smoothing Filters), 소벨 연산자(Sobel Operators), 라플라시안 필터(Laplacian Filters), 선명화 커널(Sharpening Kernels)이 있다. 각 필터는 잡음 감소(Noise Reduction), 기울기 추정(Gradient Estimation), 에지 강화(Edge Enhancement)와 같이 사전에 정의된 변환(Predetermined Transformation)을 수행하도록 설계된다. 이러한 필터의 수치 계수(Numerical Coefficients)는 일반적으로 처리 과정 전반에서 고정된 상태를 유지한다.

CNN은 합성곱 커널의 계수(Kernel Coefficients)를 학습 가능한 매개변수(Trainable Parameters)로 처리함으로써 이러한 전통적인 접근법을 확장한다. 모든 필터를 수동으로 지정하는 대신 신경망은 최적화(Optimization)를 통해 적절한 수치 가중치를 학습한다. 학습 과정에서 이러한 가중치는 이미지 분류(Image Classification), 객체 검출(Object Detection), 이미지 분할(Segmentation)과 같은 특정 목적(Objective)에 대한 성능을 향상시키는 특징 표현(Feature Representations)을 생성하도록 점진적으로 조정된다.

지역적 연결성(Local Connectivity)은 합성곱의 핵심적인 특성이다. 각 출력 활성화 값(Output Activation)은 사용 가능한 모든 입력 요소가 아니라 입력 텐서 내부의 제한된 공간적 이웃 영역(Spatial Neighborhood)에 직접적으로 의존한다. 이러한 제한된 연결성(Restricted Connectivity)은 의미 있는 시각적 패턴이 인접한 픽셀 사이의 관계로부터 자주 형성된다는 관찰을 반영한다. 또한 고차원 이미지(High-Dimensional Images)를 처리하는 데 필요한 학습 가능한 매개변수의 수를 감소시킨다.

매개변수 공유(Parameter Sharing)는 합성곱을 기존의 완전 연결 연산(Fully Connected Operations)과 구분하는 또 다른 중요한 특성이다. 동일한 커널 가중치는 입력 텐서 내부의 모든 공간적 위치에서 반복적으로 사용된다. 결과적으로 이미지의 특정 영역에서 특정 시각적 패턴에 반응하는 필터는 다른 영역에 존재하는 유사한 패턴에도 반응할 수 있다. 이러한 메커니즘은 독립적인 매개변수(Independent Parameters)의 수를 크게 감소시키면서 일관된 공간적 처리(Consistent Spatial Processing)를 지원한다.

입력 텐서 전체에 걸친 합성곱 커널의 이동은 스트라이드(Stride)라고 불리는 매개변수에 의해 제어된다. 스트라이드가 1이면 커널은 각 단계에서 하나의 공간적 위치만큼 이동하여 밀집하게 샘플링된 출력 응답(Densely Sampled Output Responses)을 생성한다. 더 큰 스트라이드 값(Stride Values)은 연속적인 커널 위치(Kernel Positions) 사이의 이동 거리를 증가시켜 출력 특징 맵의 공간 해상도(Spatial Resolution)를 감소시키고 후속 연산 요구사항(Subsequent Computational Requirements)을 줄인다.

패딩(Padding)은 합성곱이 입력 텐서의 경계(Boundaries) 주변 영역을 처리하는 방식을 결정한다. 패딩이 없으면 커널은 전체 공간적 범위(Spatial Extent)가 입력 내부에 완전히 포함되는 위치에서만 적용될 수 있다. 따라서 커널이 하나의 요소보다 큰 경우 출력 차원(Output Dimensions)은 입력 차원(Input Dimensions)보다 작아진다. 패딩은 출력 차원과 경계 동작(Boundary Behavior)을 제어하기 위해 입력 경계 주변에 추가적인 값을 도입한다.

제로 패딩(Zero Padding)은 입력 텐서 주변에 0의 값을 포함하는 인공적인 요소(Artificial Elements)를 추가하는 일반적인 기법이다. 다른 접근법으로는 반사 패딩(Reflection Padding), 복제 패딩(Replication Padding), 순환 패딩(Circular Padding)이 있다. 각 방법은 원본 이미지 경계 외부에 존재하는 정보에 대해 서로 다른 가정(Assumptions)을 도입한다. 이러한 가정은 이미지 가장자리(Image Edges) 주변의 합성곱 응답(Convolutional Responses)에 영향을 미치며 추출된 특징(Extracted Features)의 품질에도 영향을 줄 수 있다.

합성곱 출력의 공간적 차원(Spatial Dimensions)은 입력 차원(Input Dimensions), 커널 크기(Kernel Size), 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation)에 따라 결정된다. 팽창률이 1인 표준 합성곱(Standard Convolution)에서 출력 높이(Output Height)는 (H + 2P − K) / S의 내림값(Floor Value)에 1을 더하여 계산한다. 여기서 H는 입력 높이(Input Height), P는 대칭 패딩(Symmetric Padding), K는 커널 높이(Kernel Height), S는 스트라이드를 나타낸다. 동일한 원리는 출력 너비(Output Width)에도 독립적으로 적용된다.

예를 들어, 224 × 224 이미지에 스트라이드 1과 패딩 없이 3 × 3 커널을 적용하면 222 × 222 차원의 출력 특징 맵이 생성된다. 각 방향에 하나의 요소만큼 패딩을 추가하면 원래의 공간적 차원인 224 × 224를 유지할 수 있다. 동일한 패딩 구성(Padding Configuration)에서 스트라이드를 2로 증가시키면 출력 차원은 112 × 112로 감소한다.

합성곱은 여러 채널(Multiple Channels)을 포함하는 입력 텐서에 적용될 때 더욱 높은 표현력(Expressiveness)을 가진다. 표준 합성곱 계층(Standard Convolutional Layer)에서 각 필터는 모든 입력 채널(Input Channels)에 걸쳐 확장된다. RGB 이미지의 경우 3 × 3 필터는 적색(Red), 녹색(Green), 청색(Blue) 채널에 대응하는 세 개의 공간적 가중치 행렬(Spatial Weight Matrices)을 포함한다. 이러한 채널의 응답은 각 공간적 위치에서 단일 출력 활성화 값을 생성하기 위해 결합된다.

합성곱 계층(Convolutional Layer)은 일반적으로 여러 개의 독립적으로 학습 가능한 필터(Independently Trainable Filters)를 포함한다. 각 필터는 자체적인 출력 특징 맵을 생성하며, 이러한 특징 맵은 출력 채널 차원(Output Channel Dimension)을 따라 결합된다. 예를 들어, RGB 이미지에 64개의 필터를 적용하면 64개의 채널을 포함하는 출력 텐서(Output Tensor)가 생성된다. 각 채널은 원본 입력 정보(Original Input Information)에 대한 서로 다른 학습된 변환(Learned Transformation)을 나타낸다.

표준 합성곱 계층에서 학습 가능한 매개변수의 수는 커널 높이(Kernel Height), 커널 너비(Kernel Width), 입력 채널 수(Number of Input Channels), 출력 채널 수(Number of Output Channels)에 의해 결정된다. 세 개의 입력 채널에 대해 연산을 수행하는 3 × 3 크기의 필터 64개를 포함하는 계층은 1,728개의 학습 가능한 가중치를 필요로 한다. 각 출력 채널에 편향 항(Bias Term)이 포함되는 경우 추가적으로 64개의 매개변수가 필요하며, 전체 매개변수의 수는 1,792개가 된다.

합성곱은 가중치 공유(Weight Sharing)를 통해 매개변수 요구사항(Parameter Requirements)을 감소시키지만, 연산 비용(Computational Cost)은 필터가 적용되는 공간적 위치의 수에 따라 달라진다. 더 높은 입력 해상도(Input Resolution), 더 많은 채널 수(Channel Count), 더 큰 커널(Kernel)은 곱셈-누산 연산(Multiply-Accumulate Operations)의 수를 증가시킨다. 따라서 합성곱 아키텍처 설계(Convolutional Architecture Design)에서는 특징 추출 능력(Feature Extraction Capability)과 연산 효율성(Computational Efficiency) 사이의 관계를 신중하게 고려해야 한다.

합성곱은 편향이 포함되지 않는 경우 기본적으로 선형 변환(Linear Transformation)이며, 편향 항이 추가되는 경우 아핀 변환(Affine Transformation)이다. 따라서 비선형 연산(Nonlinear Operations) 없이 합성곱 계층을 연속적으로 쌓으면 결과 신경망의 표현력(Expressive Power)이 제한된다. CNN은 일반적으로 합성곱 이후에 정류 선형 유닛(Rectified Linear Unit, ReLU)과 같은 비선형 활성화 함수(Nonlinear Activation Functions)를 도입하여 복잡하고 비선형적인 관계(Nonlinear Relationships)의 학습을 지원한다.

연속적인 합성곱 계층(Successive Convolutional Layers)은 입력 텐서를 계층적 특징 표현(Hierarchical Feature Representations)으로 점진적으로 변환한다. 초기 계층(Early Layers)은 일반적으로 단순한 시각적 구조(Simple Visual Structures)에 반응하며, 중간 계층(Intermediate Layers)은 이러한 응답을 더욱 복잡한 패턴으로 결합한다. 심층 계층(Deeper Layers)은 더 넓은 공간적 영역에 걸쳐 정보를 통합하고 객체 구성 요소(Object Components), 의미적 범주(Semantic Categories), 기타 작업 특화 특성(Task-Specific Characteristics)에 대응하는 특징을 생성할 수 있다.

특정 출력 활성화 값에 영향을 미칠 수 있는 원본 입력(Original Input)의 영역을 수용 영역(Receptive Field)이라고 한다. 합성곱 계층을 연속적으로 쌓으면 일반적으로 이론적 수용 영역(Theoretical Receptive Field)이 증가하여 심층 활성화 값(Deeper Activations)이 더 넓은 이미지 영역에서 정보를 통합할 수 있게 된다. 예를 들어, 스트라이드와 팽창률이 모두 1인 두 개의 연속적인 3 × 3 합성곱 계층은 5 × 5 크기의 이론적 수용 영역을 생성한다.

합성곱은 적절한 수학적 조건(Mathematical Conditions)과 경계 조건(Boundary Conditions)에서 이동 등변성(Translation Equivariance)을 나타낸다. 입력 패턴(Input Pattern)이 공간적으로 이동하면 이에 대응하는 합성곱 응답도 동일하게 이동한다. 이러한 특성은 CNN이 이미지의 서로 다른 위치에서 유사한 특징을 검출할 수 있도록 한다. 그러나 스트라이드 기반 연산(Strided Operations), 유한한 이미지 경계(Finite Image Boundaries), 특정 패딩 구성은 정확한 이동 등변성(Exact Translation Equivariance)을 제한할 수 있다.

학습 과정에서 합성곱 가중치(Convolutional Weights)는 역전파(Backpropagation)와 기울기 기반 최적화(Gradient-Based Optimization)를 통해 갱신된다. 각 커널 가중치에 대한 손실 함수(Loss Function)의 기울기(Gradient)는 해당 가중치가 적용된 공간적 위치들의 기여도(Contributions)를 통합한다. 동일한 매개변수가 여러 위치에서 공유되기 때문에 학습 과정은 각 필터를 어떻게 조정해야 하는지를 결정할 때 수많은 지역적 이미지 영역(Local Image Regions)에서 획득한 정보를 통합한다.

현대적인 딥러닝 프레임워크(Modern Deep Learning Frameworks)는 고도로 최적화된 수치 알고리즘(Optimized Numerical Algorithms)을 사용하여 합성곱을 구현한다. 직접 합성곱(Direct Convolution), 행렬 곱셈 기반 접근법(Matrix Multiplication-Based Approaches), 위노그래드 변환(Winograd Transformations), 주파수 영역 기법(Frequency-Domain Methods)은 서로 다른 연산 전략(Computational Strategies)을 제공한다. 가장 적합한 구현 방식은 커널 차원(Kernel Dimensions), 텐서 형태(Tensor Shapes), 수치 정밀도(Numerical Precision), 하드웨어 아키텍처(Hardware Architecture), 사용 가능한 메모리 자원(Memory Resources)에 따라 달라진다.

그래픽 처리 장치(Graphics Processing Units, GPUs)와 특수 AI 가속기(Specialized AI Accelerators)는 합성곱 연산이 병렬화 가능한 수많은 수치 연산(Parallelizable Numerical Computations)을 포함하기 때문에 합성곱을 실행하는 데 특히 효과적이다. 최적화된 합성곱 구현(Optimized Convolutional Implementations)은 병렬 처리(Parallel Processing), 효율적인 메모리 접근(Efficient Memory Access), 특수 산술 연산 장치(Specialized Arithmetic Units)를 활용한다. 이러한 능력은 다양한 연산 환경(Computing Environments)에서 대규모 CNN 학습(Large-Scale CNN Training)과 실시간 시각 추론(Real-Time Visual Inference)을 지원한다.

특정 아키텍처 요구사항(Architectural Requirements)과 연산 요구사항(Computational Requirements)을 충족하기 위해 여러 합성곱 변형(Convolutional Variants)이 개발되었다. 팽창 합성곱(Dilated Convolution)은 커널 요소(Kernel Elements) 사이에 간격(Spacing)을 도입하여 수용 영역을 확장한다. 그룹 합성곱(Grouped Convolution)은 입력 채널과 출력 채널을 별도의 그룹으로 분할하며, 깊이별 분리 합성곱(Depthwise Separable Convolution)은 연산 복잡도(Computational Complexity)를 감소시키기 위해 공간적 필터링(Spatial Filtering)과 채널 통합(Channel Integration)을 서로 독립적인 연산으로 분해한다.

실제 컴퓨터 비전 시스템(Practical Computer Vision Systems)에서 합성곱은 이미지 분류(Image Classification), 객체 검출(Object Detection), 의미적 분할(Semantic Segmentation), 산업 결함 검사(Industrial Defect Inspection), 로봇 인지(Robotic Perception)를 포함한 광범위한 응용 분야를 지원한다. 작업에 특화된 특징(Task-Specific Features)을 학습하면서 공간적 정보를 보존하는 능력은 합성곱을 범용적인 연산 기반(Versatile Computational Foundation)으로 만든다. 그럼에도 불구하고 커널 구성과 아키텍처 설계는 목표 응용 분야(Target Application)의 특성에 따라 선택되어야 한다.

합성곱 연산(Convolution Operation)을 이해하는 것은 CNN의 내부 동작(Internal Behavior)을 학습하는 데 필수적이다. 입력 텐서(Input Tensors), 커널 가중치(Kernel Weights), 공간적 이웃 영역(Spatial Neighborhoods), 채널 통합(Channel Integration), 출력 특징 맵(Output Feature Maps) 사이의 상호작용은 신경망 전체에서 시각 정보가 어떻게 변환되는지를 결정한다. 이러한 원리는 커널(Kernels), 필터(Filters), 스트라이드(Stride), 패딩(Padding), 합성곱 구현(Convolution Implementation), 풀링(Pooling), 수용 영역(Receptive Fields)에 대한 후속 학습을 위한 개념적 기반(Conceptual Foundation)을 제공한다.

## 01.03 Kernel Filter Stride Padding

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

커널(Kernel), 필터(Filter), 스트라이드(Stride), 패딩(Padding)은 합성곱 신경망(Convolutional Neural Networks, CNNs) 내부에서 합성곱 연산(Convolutional Operations)이 수행되는 방식을 결정하는 기본적인 개념이다. 이러한 구성 요소는 특징 추출(Feature Extraction)의 공간적 범위(Spatial Extent), 입력 텐서(Input Tensor) 전반에 걸친 합성곱 연산의 이동, 이미지 경계(Image Boundaries)의 처리 방식을 정의한다. 이러한 구성 요소의 설정은 특징 표현(Feature Representation), 공간 해상도(Spatial Resolution), 연산 복잡도(Computational Complexity), 모델 성능(Model Performance)에 직접적인 영향을 미친다.

커널(Kernel)은 입력 텐서의 지역적 영역(Localized Regions)에 적용되는 계수(Coefficients)를 포함하는 비교적 작은 수치 행렬(Numerical Matrix)이다. 합성곱 과정에서 서로 대응하는 입력 값(Input Values)과 커널 계수(Kernel Coefficients)가 곱해지고 합산되어 출력 활성화 값(Output Activation)을 생성한다. 따라서 커널은 인접한 픽셀 값(Pixel Values) 또는 특징 활성화 값(Feature Activations)을 특정 공간적 패턴(Spatial Pattern)을 나타내는 수치적 응답(Numerical Response)으로 변환하는 지역적 연산자(Localized Computational Operator)로 작동한다.

딥러닝(Deep Learning)에서 커널(Kernel)과 필터(Filter)라는 용어는 자주 혼용되지만, 개념적으로 구분하는 것이 유용할 수 있다. 커널은 특정 입력 채널(Input Channel)에 대응하는 개별 공간적 가중치 행렬(Spatial Weight Matrix)을 의미할 수 있으며, 필터는 모든 입력 채널에 걸쳐 확장되는 전체 커널 가중치(Kernel Weights)의 집합을 의미할 수 있다. 표준 합성곱(Standard Convolution)에서 각각의 완전한 필터는 이에 대응하는 하나의 출력 특징 맵(Output Feature Map)을 생성한다.

예를 들어, 회색조 이미지(Grayscale Image)에 적용되는 합성곱 필터(Convolutional Filter)는 아홉 개의 학습 가능한 가중치(Trainable Weights)를 포함하는 단일 3 × 3 커널로 구성될 수 있다. 동일한 공간적 필터 구성(Spatial Filter Configuration)을 RGB 이미지에 적용하면 세 개의 입력 채널에 대응하는 세 개의 독립적인 3 × 3 가중치 행렬을 포함하게 된다. 결과적으로 필터는 27개의 학습 가능한 가중치를 포함하며, 채널별 응답(Channel-Wise Responses)은 단일 출력 활성화 값으로 결합된다.

커널 크기(Kernel Size)는 각각의 합성곱 연산에서 분석하는 공간적 이웃 영역(Spatial Neighborhood)을 결정한다. 일반적인 커널 차원(Kernel Dimensions)에는 1 × 1, 3 × 3, 5 × 5, 7 × 7이 포함된다. 작은 커널은 지역적 관계(Local Relationships)를 강조하며 일반적으로 더 적은 매개변수(Parameters)를 필요로 하는 반면, 큰 커널은 더 넓은 공간적 영역(Spatial Regions)의 정보를 직접적으로 통합한다. 적절한 커널 크기는 신경망이 인식해야 하는 시각적 패턴(Visual Patterns)의 특성에 따라 달라진다.

3 × 3 커널은 공간적 특징 추출(Spatial Feature Extraction)과 연산 효율성(Computational Efficiency) 사이에서 실용적인 균형을 제공하기 때문에 현대적인 CNN 아키텍처(Modern CNN Architectures)에서 널리 사용된다. 이 커널은 중앙 요소(Central Element)와 주변의 여덟 개 이웃 요소(Surrounding Neighbors)를 분석하여 신경망이 지역적 에지(Localized Edges), 텍스처(Textures), 기하학적 구조(Geometric Structures)를 식별할 수 있도록 한다. 여러 개의 연속적인 3 × 3 합성곱 계층(Convolutional Layers)은 지나치게 큰 개별 커널을 사용하지 않고도 더 넓은 수용 영역(Receptive Fields)을 형성할 수 있다.

예를 들어, 스트라이드(Stride)와 팽창률(Dilation)이 모두 1인 두 개의 연속적인 3 × 3 합성곱 계층은 5 × 5 크기의 이론적 수용 영역(Theoretical Receptive Field)을 형성한다. 입력 채널(Input Channels), 중간 채널(Intermediate Channels), 출력 채널(Output Channels)의 수가 동일한 경우, 이러한 두 계층은 단일 5 × 5 합성곱 계층보다 더 적은 가중치를 필요로 한다. 계층 사이에 비선형 활성화 함수(Nonlinear Activation Functions)를 도입하면 신경망의 표현 능력(Representational Capacity)을 더욱 향상시킬 수 있다.

1 × 1 합성곱(1 × 1 Convolution)은 인접한 공간적 위치(Neighboring Spatial Positions)를 직접적으로 분석하지 않기 때문에 다른 기능을 수행한다. 대신 각각의 개별적인 공간적 위치에서 입력 채널 전반의 정보를 결합한다. 이러한 연산은 채널 축소(Channel Reduction), 채널 확장(Channel Expansion), 특징 변환(Feature Transformation), 연산 최적화(Computational Optimization)에 일반적으로 사용된다. GoogLeNet, ResNet, MobileNet과 같은 아키텍처는 이러한 목적을 위해 점별 합성곱(Pointwise Convolution)을 광범위하게 활용한다.

5 × 5 및 7 × 7 커널과 같은 대형 커널(Larger Kernels)은 단일 합성곱 연산 내부에서 더욱 광범위한 공간적 관계(Spatial Relationships)를 포착할 수 있다. 이러한 커널은 초기 특징 추출 단계(Early Feature Extraction Stages) 또는 더 넓은 문맥 정보(Contextual Information)가 필요한 응용 분야에서 유용할 수 있다. 그러나 커널 차원을 증가시키면 학습 가능한 가중치와 산술 연산(Arithmetic Operations)의 수도 증가한다. 따라서 대형 커널 설계(Large-Kernel Designs)는 공간적 포괄 범위(Spatial Coverage)와 연산 요구사항(Computational Requirements) 사이의 균형을 고려해야 한다.

고전적 컴퓨터 비전(Classical Computer Vision)에서 커널 계수(Kernel Coefficients)는 일반적으로 특정 이미지 변환(Image Transformations)을 수행하도록 수동으로 정의된다. 가우시안 커널(Gaussian Kernels)은 평활화(Smoothing)를 강조하고, 소벨 커널(Sobel Kernels)은 방향성 밝기 기울기(Directional Intensity Gradients)를 추정하며, 라플라시안 커널(Laplacian Kernels)은 급격한 공간적 변화(Rapid Spatial Variations)를 강조한다. 이러한 사전 정의된 필터(Predefined Filters)는 수학적으로 해석 가능한 응답(Mathematically Interpretable Responses)을 제공한다. CNN은 학습 데이터(Training Data)로부터 커널 계수를 자동으로 학습할 수 있도록 함으로써 이러한 접근법을 일반화한다.

합성곱 계층(Convolutional Layer)은 일반적으로 여러 개의 독립적으로 학습 가능한 필터(Independently Trainable Filters)를 포함한다. 각 필터는 입력 텐서에 대한 서로 다른 변환을 학습하여 고유한 특징 맵(Feature Map)을 생성할 수 있다. 필터의 수를 증가시키면 출력 채널의 수가 증가하고 특징 다양성(Feature Diversity)이 잠재적으로 향상될 수 있다. 그러나 과도한 채널 확장(Channel Expansion)은 메모리 사용량(Memory Consumption), 연산 지연 시간(Computational Latency), 학습 데이터가 제한적인 경우 과적합(Overfitting)의 위험을 증가시킬 수 있다.

표준 합성곱 계층에서 학습 가능한 가중치의 수는 커널 높이(Kernel Height), 커널 너비(Kernel Width), 입력 채널 수(Input Channel Count), 출력 채널 수(Output Channel Count)를 곱하여 계산한다. 예를 들어, 32개의 입력 채널에 대해 연산을 수행하는 3 × 3 크기의 필터 64개를 포함하는 계층은 18,432개의 가중치를 필요로 한다. 각 출력 채널에 하나의 편향 매개변수(Bias Parameter)를 포함하면 전체 학습 가능한 매개변수의 수는 18,496개로 증가한다.

스트라이드(Stride)는 연속적인 합성곱 연산 사이에서 합성곱 커널이 이동하는 공간적 변위(Spatial Displacement)를 결정한다. 스트라이드가 1이면 커널은 수평 또는 수직 차원(Horizontal or Vertical Dimension)을 따라 하나의 요소만큼 이동하여 신경망이 밀집하게 중첩된 입력 영역(Densely Overlapping Input Regions)을 평가할 수 있도록 한다. 이러한 구성은 일반적으로 더 큰 스트라이드보다 많은 공간적 정보(Spatial Information)를 보존하며, 세밀한 특징 위치 추정(Feature Localization)이 필요한 경우 특히 유용하다.

스트라이드가 2이면 커널은 각 단계에서 두 개의 공간적 위치만큼 이동한다. 이러한 구성은 출력 활성화 값(Output Activations)의 수를 감소시키고 합성곱 연산 내부에서 직접 공간적 다운샘플링(Spatial Downsampling)을 수행한다. 스트라이드 합성곱(Strided Convolution)은 학습된 특징(Learned Features)을 추출하는 동시에 특징 맵의 차원(Feature Map Dimensions)을 감소시키기 위해 자주 사용되며, 현대적인 CNN 아키텍처에서 별도의 풀링 연산(Pooling Operations)에 대한 대안을 제공한다.

스트라이드를 증가시키면 더 적은 공간적 위치에서 합성곱이 수행되기 때문에 연산 요구사항을 크게 감소시킬 수 있다. 예를 들어, 두 공간적 차원 모두에서 스트라이드를 1에서 2로 변경하면 출력 특징 맵의 면적(Output Feature Map Area)을 원래 크기의 약 4분의 1로 감소시킬 수 있다. 이러한 감소는 후속 특징 맵(Subsequent Feature Maps)을 저장하는 데 필요한 메모리도 줄이며, 추론 효율성(Inference Efficiency)을 향상시킬 수 있다.

그럼에도 불구하고 과도한 공간적 다운샘플링(Aggressive Spatial Downsampling)은 중요한 시각적 정보를 제거할 수 있다. 특징 맵이 지나치게 압축되면 작은 객체(Small Objects), 좁은 경계(Narrow Boundaries), 미세한 텍스처(Fine Textures), 미묘한 제조 결함(Subtle Manufacturing Defects)을 구분하기 어려워질 수 있다. 따라서 의미적 분할(Semantic Segmentation), 의료 영상(Medical Imaging), 산업 검사(Industrial Inspection)와 같은 응용 분야에서는 작업 관련 공간적 세부 정보(Task-Relevant Spatial Details)를 보존하기 위해 신중한 스트라이드 선택(Stride Selection)이 요구되는 경우가 많다.

스트라이드는 높이와 너비 차원(Height and Width Dimensions)에 대해 독립적으로 설정할 수 있다. 1 × 1 또는 2 × 2 스트라이드와 같은 대칭적 구성(Symmetric Configurations)이 일반적이지만, 입력 데이터가 각 축을 따라 서로 다른 공간적 특성(Spatial Characteristics)을 나타내는 경우 비대칭 스트라이드(Asymmetric Strides)가 유용할 수 있다. 이러한 구성은 길게 늘어난 이미지(Elongated Images), 라인 스캔 영상 시스템(Line-Scan Imaging Systems), 서로 다른 공간적 샘플링 요구사항(Spatial Sampling Requirements)을 가진 특수 센서 표현(Specialized Sensor Representations)에 적합할 수 있다.

패딩(Padding)은 합성곱 연산이 입력 텐서의 경계(Boundaries)를 처리하는 방식을 결정한다. 커널이 이미지 경계에 접근하면 일부 커널 요소(Kernel Elements)가 사용 가능한 입력 영역(Input Region)의 외부로 확장될 수 있다. 패딩이 없으면 전체 커널이 입력 내부에 완전히 포함되는 위치에서만 합성곱을 수행할 수 있다. 이러한 제약으로 인해 커널이 하나의 요소보다 큰 경우 공간적 차원(Spatial Dimensions)이 감소한다.

제로 패딩(Zero Padding)은 입력 텐서 주변에 0의 값을 포함하는 인공적인 요소(Artificial Elements)를 추가함으로써 이러한 한계를 해결한다. 스트라이드와 팽창률이 모두 1인 3 × 3 커널의 경우 모든 방향에 하나의 요소만큼 패딩을 추가하면 원래의 공간적 차원(Original Spatial Dimensions)을 유지할 수 있다. 이러한 접근법은 특징 맵 해상도(Feature Map Resolution)를 지속적으로 감소시키지 않고도 합성곱 계층을 연속적으로 쌓을 수 있도록 하며, CNN 구현(CNN Implementations)에서 널리 사용된다.

유효 패딩(Valid Padding)은 일반적으로 인공적인 경계 요소(Artificial Boundary Elements)를 추가하지 않고 수행되는 합성곱을 의미한다. 예를 들어, 32 × 32 입력에 스트라이드 1을 가진 3 × 3 커널을 적용하면 30 × 30 출력 특징 맵이 생성된다. 이러한 구성은 인공적인 경계 값(Synthetic Boundary Values)의 도입을 방지하지만, 반복적인 유효 합성곱(Valid Convolution)은 공간적 차원을 점진적으로 감소시키고 이미지 경계 주변에 위치한 픽셀의 연산 참여(Participation)를 제한한다.

동일 패딩(Same Padding)은 스트라이드가 1일 때 입력의 공간적 차원(Input Spatial Dimensions)을 유지하도록 설계된다. 팽창률이 1인 홀수 크기 커널(Odd-Sized Kernel)의 경우 대칭 패딩(Symmetric Padding)은 일반적으로 커널 크기에서 1을 뺀 후 그 결과를 2로 나누어 계산할 수 있다. 3 × 3 커널은 각 방향에 하나의 패딩 요소(Padding Element)를 필요로 하며, 5 × 5 커널은 각 방향에 두 개의 패딩 요소를 필요로 한다.

스트라이드가 1보다 큰 경우 동일 패딩은 일반적으로 입력 차원(Input Dimension)을 스트라이드로 나눈 값의 올림값(Ceiling)과 동일한 출력 차원(Output Dimension)을 생성한다. 커널 크기와 입력 차원에 따라 필요한 패딩은 비대칭적(Asymmetric)일 수 있다. 서로 다른 딥러닝 프레임워크(Deep Learning Frameworks)는 패딩 규약(Padding Conventions)을 서로 다르게 구현할 수 있으므로 모델 개발(Model Development) 과정에서 출력 텐서 차원(Output Tensor Dimensions)을 명시적으로 검증하는 것이 중요하다.

대안적인 패딩 기법(Alternative Padding Methods)에는 반사 패딩(Reflection Padding), 복제 패딩(Replication Padding), 순환 패딩(Circular Padding)이 포함된다. 반사 패딩은 경계 값을 거울처럼 반사하여 입력을 확장하는 반면, 복제 패딩은 가장 가까운 경계 요소(Nearest Boundary Elements)를 반복한다. 순환 패딩은 입력 텐서의 서로 반대되는 경계(Opposite Boundaries)를 연결한다. 각 방법은 공간적 연속성(Spatial Continuity)에 대해 서로 다른 가정을 도입하며, 이미지 경계 주변의 합성곱 응답(Convolutional Responses) 품질에 영향을 미칠 수 있다.

패딩 선택(Padding Selection)은 경계 정보(Boundary Information)가 물리적 또는 의미적 중요성(Physical or Semantic Significance)을 가지는 응용 분야에서 특히 중요하다. 제로 패딩은 인공적인 밝기 변화(Artificial Intensity Transitions)를 발생시킬 수 있는 반면, 반사 패딩은 특정 이미지 복원 작업(Image Restoration Tasks)에서 지역적 연속성(Local Continuity)을 더욱 효과적으로 보존할 수 있다. 순환 패딩은 주기적 신호(Periodic Signals) 또는 파노라마 표현(Panoramic Representations)에 적합할 수 있다. 모든 시각 처리 문제(Visual Processing Problems)에 보편적으로 최적인 단일 패딩 기법은 존재하지 않는다.

합성곱 출력의 공간적 차원(Spatial Dimensions)은 입력 크기(Input Size), 커널 크기(Kernel Size), 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation)에 의해 공동으로 결정된다. 팽창률이 1이고 대칭 패딩을 사용하는 표준 합성곱에서 출력 높이(Output Height)는 (H + 2P − K) / S의 내림값(Floor Value)에 1을 더하여 계산한다. 여기서 H는 입력 높이(Input Height), P는 패딩(Padding), K는 커널 높이(Kernel Height), S는 스트라이드(Stride)를 나타낸다.

예를 들어, 224 × 224의 공간적 차원을 가진 입력 이미지를 고려할 수 있다. 스트라이드 1과 패딩 1을 가진 3 × 3 커널을 적용하면 224 × 224 크기의 출력이 생성된다. 스트라이드를 2로 변경하면 112 × 112 크기의 출력이 생성된다. 스트라이드를 2로 유지하면서 패딩을 제거하면 111 × 111 크기의 출력이 생성되며, 이는 이러한 매개변수들이 특징 맵 해상도(Feature Map Resolution)를 어떻게 공동으로 결정하는지를 보여준다.

팽창률(Dilation)은 합성곱 커널의 공간적 포괄 범위(Spatial Coverage)를 제어하기 위한 추가적인 메커니즘을 제공한다. 팽창 커널(Dilated Kernel)은 인접한 커널 요소 사이에 간격(Spacing)을 도입하여 학습 가능한 가중치의 수를 증가시키지 않고도 합성곱이 더 넓은 입력 영역을 분석할 수 있도록 한다. 예를 들어, 팽창률(Dilation Rate)이 2인 3 × 3 커널은 5 × 5 커널과 동일한 유효 공간적 범위(Effective Spatial Extent)를 가진다.

커널 크기(Kernel Size), 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation)은 CNN의 수용 영역(Receptive Field)에 종합적으로 영향을 미친다. 더 큰 커널과 증가된 팽창률은 개별 연산이 분석하는 공간적 영역을 확장하는 반면, 스트라이드 계층(Strided Layers)은 원본 입력을 기준으로 인접한 특징 활성화 값(Adjacent Feature Activations) 사이의 간격을 증가시킨다. 이러한 관계는 심층 계층(Deeper Layers)이 지역적 특징(Local Features)을 더욱 광범위한 문맥적 표현(Contextual Representations)으로 얼마나 효율적으로 통합할 수 있는지를 결정한다.

연산적 관점(Computational Perspective)에서 커널 크기와 채널 수는 주로 매개변수 요구사항(Parameter Requirements)을 결정하는 반면, 출력의 공간적 차원은 산술 연산의 수에 큰 영향을 미친다. 스트라이드와 패딩은 학습 가능한 커널 가중치의 수를 직접적으로 변경하지 않지만, 이러한 가중치가 적용되는 위치의 수에는 영향을 미친다. 이러한 차이를 이해하는 것은 정확한 CNN 복잡도 추정(CNN Complexity Estimation)을 위해 필수적이다.

PyTorch, TensorFlow, Keras, JAX 기반 라이브러리(JAX-Based Libraries)와 같은 현대적인 딥러닝 프레임워크는 설정 가능한 합성곱 연산자(Configurable Convolutional Operators)를 제공한다. 개발자는 아키텍처 요구사항(Architectural Requirements)에 따라 커널 차원(Kernel Dimensions), 출력 채널 수(Output Channel Counts), 스트라이드 값(Stride Values), 패딩 구성(Padding Configurations), 팽창률(Dilation Rates)을 지정할 수 있다. 이러한 프레임워크가 합성곱 연산을 자동화하더라도 기본적인 매개변수를 이해하는 것은 텐서 형태 디버깅(Tensor Shape Debugging)과 신뢰할 수 있는 신경망 설계(Reliable Network Design)를 위해 여전히 필수적이다.

실제 CNN 아키텍처(Practical CNN Architectures)에서 이러한 매개변수는 연속적인 처리 단계(Successive Processing Stages)에 따라 서로 다르게 선택된다. 초기 계층(Early Layers)은 세밀한 시각적 특징(Detailed Visual Features)을 추출하기 위해 공간 해상도를 보존할 수 있으며, 중간 계층(Intermediate Layers)은 특징 맵 차원을 점진적으로 감소시키고 채널 수를 증가시킨다. 심층 계층은 의미적 추상화(Semantic Abstraction)와 문맥 정보(Contextual Information)를 강조할 수 있다. 이러한 점진적 변환(Progressive Transformation)은 공간적 세부 정보(Spatial Detail), 특징 다양성(Feature Diversity), 연산 효율성(Computational Efficiency) 사이의 균형을 확립한다.

산업용 컴퓨터 비전(Industrial Computer Vision)과 로봇 인지 시스템(Robotic Perception Systems)은 운용 제약조건(Operational Constraints)에 대한 추가적인 고려를 필요로 한다. 작은 표면 결함(Small Surface Defects)을 검출하려면 제한적인 다운샘플링(Limited Downsampling)과 상대적으로 높은 해상도의 특징 맵(High-Resolution Feature Maps)이 필요할 수 있는 반면, 실시간 로봇 항법(Real-Time Robotic Navigation)은 스트라이드 합성곱을 통한 연산 효율성을 우선시할 수 있다. 따라서 커널, 필터, 스트라이드, 패딩의 구성은 입력 데이터의 물리적 특성(Physical Characteristics)과 배포 환경(Deployment Environment)을 모두 반영해야 한다.

대표적인 구현 오류(Common Implementation Errors)에는 호환되지 않는 커널 차원의 선택, 잘못된 패딩의 적용, 의도하지 않은 공간적 다운샘플링(Unintended Spatial Downsampling)의 도입, 입력 채널(Input Channels)과 출력 필터(Output Filters)의 혼동 등이 포함된다. 이러한 오류는 텐서 형태 불일치(Tensor Shape Mismatches)를 발생시키거나 명시적인 오류 없이 모델 성능을 저하시킬 수 있다. 입력 및 출력 텐서 차원에 대한 체계적인 검증(Systematic Verification)은 합성곱 계층이 의도된 아키텍처 설계(Intended Architectural Design)에 따라 일관되게 작동하도록 보장하는 데 도움을 준다.

궁극적으로 커널(Kernel), 필터(Filter), 스트라이드(Stride), 패딩(Padding)은 합성곱 특징 추출(Convolutional Feature Extraction)의 기본적인 구성을 정의한다. 커널은 지역적 공간 변환(Local Spatial Transformations)을 결정하고, 필터는 학습된 특징 채널(Learned Feature Channels)을 형성하며, 스트라이드는 공간적 샘플링(Spatial Sampling)을 제어하고, 패딩은 경계 동작(Boundary Behavior)을 관리한다. 이러한 구성 요소 사이의 상호작용(Interactions)을 이해하는 것은 처음부터 합성곱 구현(Convolution from Scratch), 풀링 연산(Pooling Operations)의 학습, 수용 영역(Receptive Fields)의 계산, CNN 아키텍처 내부의 특징 맵(Feature Maps) 분석을 위한 필수적인 기반을 제공한다.

## 01.04 Convolution from Scratch [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

처음부터 합성곱 구현(Convolution from Scratch)은 합성곱 신경망(Convolutional Neural Networks, CNNs)의 내부 연산 메커니즘(Internal Computational Mechanisms)을 이해하기 위한 실용적인 기반을 제공한다. 현대적인 딥러닝 프레임워크(Deep Learning Frameworks)는 고도로 최적화된 합성곱 연산자(Convolutional Operators)를 제공하지만, 이러한 연산을 직접 구현하면 입력 텐서(Input Tensors), 커널 가중치(Kernel Weights), 공간적 인덱싱(Spatial Indexing), 채널 통합(Channel Integration), 스트라이드(Stride), 패딩(Padding)이 어떻게 상호작용하여 출력 특징 맵(Output Feature Maps)을 생성하는지를 이해할 수 있다.

기본적인 합성곱 구현(Convolution Implementation)은 회색조 이미지(Grayscale Image)를 나타내는 이차원 입력 행렬(Two-Dimensional Input Matrix)과 합성곱 커널(Convolutional Kernel)을 나타내는 더 작은 수치 행렬(Numerical Matrix)에서 시작한다. 입력 행렬은 픽셀 밝기 값(Pixel Intensities) 또는 중간 특징 활성화 값(Intermediate Feature Activations)을 포함하며, 커널은 인접한 값들이 어떻게 결합되는지를 결정하는 계수(Coefficients)를 포함한다. 두 행렬은 초기 단계에서 NumPy가 제공하는 수치 배열(Numerical Arrays)을 사용하여 표현할 수 있다.

기본 연산(Fundamental Operation)은 커널을 지역적 입력 영역(Localized Input Region) 위에 배치하고, 서로 대응하는 요소를 곱한 후, 그 결과를 합산하는 과정으로 구성된다. 각각의 합산(Summation)은 특정 공간적 위치(Spatial Position)에 대응하는 단일 출력 활성화 값(Output Activation)을 생성한다. 이러한 절차를 모든 유효한 커널 위치(Valid Kernel Positions)에서 반복하면 입력에 대한 커널의 응답(Kernel Response)을 나타내는 완전한 출력 특징 맵(Output Feature Map)이 생성된다.

수학적 합성곱(Mathematical Convolution)에서는 커널을 입력에 적용하기 전에 두 공간적 차원(Spatial Dimensions)을 따라 반전한다. 그러나 대부분의 딥러닝 프레임워크는 커널을 반전하지 않는 교차 상관(Cross-Correlation)을 구현한다. 따라서 표준 CNN 계층(Standard CNN Layers)의 동작을 재현하기 위한 처음부터의 구현(From-Scratch Implementation)은 특정 신호 처리 응용 분야(Signal Processing Application)에서 수학적 합성곱이 명시적으로 요구되지 않는 한 교차 상관을 사용해야 한다.

5 × 5 차원의 회색조 입력 행렬(Grayscale Input Matrix)과 3 × 3 차원의 커널을 고려할 수 있다. 스트라이드가 1이고 패딩이 적용되지 않는 경우 커널은 각 공간적 차원을 따라 세 개의 유효한 위치(Valid Positions)에 배치될 수 있다. 결과적으로 출력 특징 맵은 3 × 3 차원을 가지며, 각각의 출력 요소(Output Element)는 아홉 번의 요소별 곱셈(Element-Wise Multiplications)과 그 곱셈 결과의 합산을 통해 계산된다.

수치적 예제(Numerical Example)로 [1, 2, 3], [4, 5, 6], [7, 8, 9]의 행을 포함하는 지역적 입력 영역을 고려할 수 있다. [−1, 0, 1], [−1, 0, 1], [−1, 0, 1]의 행을 포함하는 커널을 교차 상관(Cross-Correlation)을 통해 적용하면 출력 값(Output Value)은 6이 된다. 이러한 응답은 해당 영역 내부의 수평 밝기 변화(Horizontal Intensity Variation)를 나타내며, 수치적 커널 계수(Numerical Kernel Coefficients)가 수직 에지(Vertical Edges)를 어떻게 검출할 수 있는지를 보여준다.

가장 단순한 구현은 두 개의 중첩 반복문(Nested Loops)을 사용하여 출력 특징 맵의 공간적 차원을 순회한다. 외부 반복문(Outer Loop)은 수직 출력 좌표(Vertical Output Coordinate)를 제어하고, 내부 반복문(Inner Loop)은 수평 좌표(Horizontal Coordinate)를 제어한다. 각 반복 단계(Iteration)에서 이에 대응하는 입력 영역을 추출하고, 커널과 요소별 곱셈(Element-Wise Multiplication)을 수행한 후, 합산을 통해 출력 값을 획득한다.

이러한 반복문을 실행하기 전에 구현에서는 출력 텐서(Output Tensor)의 차원을 계산해야 한다. 팽창률이 1이고 대칭 패딩(Symmetric Padding)이 적용되는 경우 출력 높이(Output Height)는 (H + 2P − K) / S의 내림값(Floor Value)에 1을 더하여 계산한다. 동일한 계산은 너비(Width)에 대해서도 독립적으로 수행된다. 출력 배열(Output Array)을 사전에 할당하면 합성곱 과정에서 반복적인 메모리 할당(Memory Allocation)을 방지할 수 있다.

스트라이드(Stride)는 각각의 출력 좌표(Output Coordinate)에 대응하는 스트라이드 값을 곱하는 방식으로 직접 구현에 반영된다. 스트라이드가 1이면 연속적인 출력 위치(Consecutive Output Positions)는 인접한 입력 위치(Adjacent Input Locations)에 대응한다. 스트라이드가 2이면 각 입력 영역의 시작 위치(Starting Position)는 두 개의 요소만큼 이동한다. 이러한 인덱싱 메커니즘(Indexing Mechanism)은 합성곱 연산 내부에서 직접 공간적 다운샘플링(Spatial Downsampling)이 수행될 수 있도록 한다.

패딩(Padding)은 확장된 입력 배열(Expanded Input Array)을 구성하고 원본 이미지를 중앙 영역(Central Region)에 배치하는 방식으로 구현할 수 있다. 제로 패딩(Zero Padding)의 경우 추가적인 경계 요소(Boundary Elements)는 0으로 초기화된다. NumPy는 이러한 연산을 단순화하는 패딩 유틸리티(Padding Utilities)를 제공하지만, 확장된 배열을 직접 할당하는 방식 역시 인공적인 경계 값(Artificial Boundary Values)이 이미지 가장자리 주변의 합성곱 응답(Convolutional Responses)에 어떻게 영향을 미치는지를 이해하는 데 도움이 된다.

예를 들어, 5 × 5 입력에 3 × 3 커널, 스트라이드 1, 하나의 요소만큼의 대칭 패딩을 적용하면 5 × 5 출력이 생성된다. 패딩이 적용된 입력(Padded Input)은 7 × 7 차원을 가지므로 커널은 원본 이미지 경계(Original Image Boundaries)에 대응하는 위치에서도 연산을 수행할 수 있다. 패딩이 없는 경우 출력은 3 × 3 차원을 가지며, 이는 패딩과 공간 해상도(Spatial Resolution) 사이의 직접적인 관계를 보여준다.

초기 구현에서는 고정 커널(Fixed Kernels)을 사용하여 수치적 동작(Numerical Behavior)을 검증할 수 있다. 각각 9분의 1의 값을 가지는 아홉 개의 계수로 구성된 평균화 커널(Averaging Kernel)은 지역적 평활화(Local Smoothing)를 수행하는 반면, 소벨 커널(Sobel Kernel)은 방향성 밝기 변화(Directional Intensity Changes)를 강조한다. 중앙에 1을 포함하고 나머지 요소가 모두 0인 항등 커널(Identity Kernel)은 스트라이드 1과 적절한 패딩을 사용할 경우 원본 입력을 재현한다. 이러한 예제는 검증(Validation)을 위한 예측 가능한 결과를 제공한다.

합성곱을 회색조 이미지에서 컬러 이미지(Color Images)로 확장하려면 추가적인 채널 차원(Channel Dimension)이 필요하다. RGB 이미지는 C × H × W 차원의 입력 텐서로 표현할 수 있으며, 여기서 C는 3이다. 표준 합성곱 필터(Standard Convolutional Filter)는 각각의 입력 채널에 대응하는 공간적 커널(Spatial Kernel)을 포함해야 한다. 개별 채널 응답(Individual Channel Responses)은 각 공간적 위치에서 단일 출력 활성화 값을 생성하기 위해 누적된다.

RGB 이미지에 대해 연산을 수행하는 3 × 3 필터의 경우 각각의 출력 활성화 값은 27번의 요소별 곱셈을 포함한다. 세 개의 입력 채널 각각에 대해 아홉 번의 곱셈이 수행되며, 모든 곱셈 결과가 합산된다. 이러한 계산은 표준 합성곱이 개별 채널 내부의 공간적 관계(Spatial Relationships)와 서로 다른 채널 사이의 수치적 관계(Numerical Relationships)를 동시에 통합한다는 것을 보여준다.

완전한 합성곱 계층(Complete Convolutional Layer)은 일반적으로 단일 필터가 아니라 여러 개의 필터를 포함한다. 각 필터는 모든 입력 채널에 걸쳐 확장되는 독립적인 가중치 집합(Independent Collection of Weights)을 가진다. 채널 선두 구현(Channels-First Implementation)에서 전체 가중치 텐서(Weight Tensor)는 C_out × C_in × K_h × K_w 차원을 사용하여 구성할 수 있다. 여기서 첫 번째 차원은 출력 필터(Output Filters)의 수를 나타내며, 두 번째 차원은 입력 채널(Input Channels)의 수를 나타낸다.

출력 필터 전체를 순회하는 추가적인 반복문을 도입함으로써 구현을 확장할 수 있다. 각각의 필터에 대해 모든 유효한 공간적 위치와 입력 채널에 걸쳐 합성곱 연산이 수행된다. 결과적으로 생성된 특징 맵은 C_out × H_out × W_out 차원을 가진 출력 텐서에 저장된다. 따라서 각각의 출력 채널(Output Channel)은 원본 입력 텐서(Original Input Tensor)에 대한 서로 다른 변환(Transformation)을 나타낸다.

편향 매개변수(Bias Parameters)는 각각의 출력 채널에 추가적으로 조정 가능한 오프셋(Adjustable Offset)을 제공하기 위해 합성곱 계층에 일반적으로 포함된다. 입력 값과 커널 가중치의 곱셈 결과를 누적한 후 이에 대응하는 편향 값(Bias Value)을 출력 활성화 값에 더한다. 따라서 64개의 필터를 포함하는 계층은 일반적으로 64개의 편향 매개변수를 포함하며, 각각의 편향은 해당 특징 맵 내부의 모든 공간적 위치에서 공유된다.

배치 처리(Batch Processing)는 입력 및 출력 텐서에 또 다른 차원을 도입한다. 이미지 배치(Image Batch)는 N × C_in × H × W 규약(Convention)을 사용하여 표현할 수 있으며, 여기서 N은 독립적인 샘플(Independent Samples)의 수를 나타낸다. 단순한 구현에서는 배치 차원(Batch Dimension)을 순회하는 외부 반복문을 추가하고, 각각의 결과를 독립적으로 저장하면서 모든 이미지에 동일한 합성곱 가중치(Convolutional Weights)와 편향 매개변수를 적용한다.

합성곱 과정에서 사용되는 수치 데이터 유형(Numerical Data Type)은 신중하게 선택해야 한다. 원시 이미지(Raw Images)는 일반적으로 부호 없는 8비트 정수(Unsigned 8-bit Integers)로 저장되지만, 합성곱 계산은 음수 값(Negative Values), 소수 값(Fractional Values), 원래 밝기 범위(Original Intensity Range)를 초과하는 값을 생성할 수 있다. 연산 전에 입력 배열(Input Arrays)과 커널 가중치를 부동소수점 표현(Floating-Point Representations)으로 변환하면 의도하지 않은 정수 오버플로(Integer Overflow)를 방지하고 더욱 신뢰할 수 있는 수치 계산(Numerical Calculations)을 지원할 수 있다.

강건한 구현(Robust Implementation)은 높이와 너비 축(Height and Width Axes)을 따라 독립적인 커널 차원(Kernel Dimensions), 스트라이드 값(Stride Values), 패딩 값(Padding Values)도 지원해야 한다. 정사각형 커널(Square Kernels)과 대칭적 구성(Symmetric Configurations)이 일반적이지만, 직사각형 커널(Rectangular Kernels)과 비대칭적 공간 설정(Asymmetric Spatial Settings)은 특수한 시각 데이터(Specialized Visual Data)에 유용할 수 있다. 이러한 방식으로 구현을 일반화하면 유연성(Flexibility)이 향상되고 기존 합성곱 연산자(Established Convolutional Operators)와 더욱 유사한 동작을 구현할 수 있다.

팽창률(Dilation)은 각각의 합성곱 영역 내부에서 샘플링되는 입력 요소(Sampled Input Elements) 사이의 간격을 변경함으로써 도입할 수 있다. 연속적인 입력 값을 선택하는 대신 팽창 합성곱(Dilated Convolution)은 지정된 간격(Specified Interval)으로 분리된 요소를 선택한다. 유효 커널 크기(Effective Kernel Size)는 D × (K − 1) + 1이 되며, 여기서 D는 팽창률(Dilation Rate)을 나타낸다. 출력 차원 계산(Output Dimension Calculations)은 이러한 확장된 공간적 범위(Expanded Spatial Extent)를 고려해야 한다.

명시적인 중첩 반복문(Explicit Nested Loops)을 통해 합성곱을 구현하면 뛰어난 개념적 투명성(Conceptual Transparency)을 제공하지만, 일반적으로 Python에서는 제한적인 연산 효율성(Computational Efficiency)을 나타낸다. 각각의 반복문 실행(Loop Iteration)은 인터프리터 오버헤드(Interpreter Overhead)를 발생시키며, 입력 영역을 반복적으로 추출하면 메모리 접근 비용(Memory Access Costs)이 증가할 수 있다. 이러한 한계는 대형 이미지(Large Images), 다수의 필터(Numerous Filters), 여러 입력 채널(Multiple Input Channels), 큰 배치 크기(Large Batch Sizes)를 처리할 때 더욱 중요해진다.

벡터화(Vectorization)는 연산 효율성을 향상시키기 위한 실용적인 접근법을 제공한다. Python 반복문을 통해 개별적인 곱셈과 합산을 수행하는 대신 수치 연산 라이브러리(Numerical Libraries)는 전체 배열에 대해 이러한 연산을 실행할 수 있다. 예를 들어, 추출된 입력 영역과 필터 사이의 요소별 곱셈을 수행한 후 단일 배열 합산(Array Summation)을 적용하면 인터프리터가 명시적으로 처리해야 하는 연산의 수를 감소시킬 수 있다.

더욱 발전된 최적화 기법(Optimization Technique)은 일반적으로 im2col이라고 약칭되는 이미지-열 변환(Image-to-Column Transformation)이다. 이러한 접근법은 서로 중첩되는 입력 영역(Overlapping Input Regions)을 이차원 행렬(Two-Dimensional Matrix)의 열(Columns)로 재배열하고, 합성곱 필터의 형태를 또 다른 행렬로 변환한다. 이후 합성곱은 행렬 곱셈(Matrix Multiplication)을 통해 수행될 수 있으며, 이를 통해 최적화된 선형대수 라이브러리(Optimized Linear Algebra Libraries)가 많은 연산을 동시에 실행할 수 있다.

im2col은 연산 처리량(Computational Throughput)을 크게 향상시킬 수 있지만, 서로 중첩되는 입력 영역이 반복적으로 표현되기 때문에 임시 메모리 요구사항(Temporary Memory Requirements)을 증가시킬 수 있다. 대안적인 구현(Alternative Implementations)은 불필요한 메모리 중복(Memory Duplication)을 감소시키기 위해 스트라이드 기반 배열 뷰(Strided Array Views), 직접 합성곱(Direct Convolution), 특수 연산 커널(Specialized Computational Kernels)을 사용할 수 있다. 적절한 전략은 입력 차원(Input Dimensions), 커널 크기(Kernel Size), 하드웨어 특성(Hardware Characteristics), 사용 가능한 메모리(Available Memory)에 따라 달라진다.

순전파 합성곱 구현(Forward Convolution Implementation)은 이후 역전파(Backpropagation)를 지원하도록 확장할 수 있다. 학습 과정에서는 입력 활성화 값(Input Activations), 커널 가중치(Kernel Weights), 편향 매개변수(Bias Parameters)에 대한 기울기(Gradients)를 계산해야 한다. 각각의 커널 가중치에 대한 기울기는 해당 가중치가 적용된 모든 공간적 위치와 배치 샘플(Batch Samples)의 기여도(Contributions)를 누적하며, 이는 합성곱 아키텍처(Convolutional Architectures)의 매개변수 공유 메커니즘(Parameter-Sharing Mechanism)을 반영한다.

입력 요소(Input Elements)에 대한 기울기는 해당 요소에 의존하는 모든 출력 활성화 값의 기여도를 누적하여 계산한다. 합성곱 영역(Convolutional Regions)은 자주 중첩되기 때문에 단일 입력 요소가 여러 출력 위치(Output Positions)에 영향을 미칠 수 있다. 편향 기울기(Bias Gradients)는 공간적 위치와 배치 샘플 전체에 걸쳐 이에 대응하는 출력 기울기(Output Gradients)를 합산하여 획득한다. 이러한 관계는 합성곱 계층을 처음부터 학습(Training from Scratch)하기 위한 기반을 확립한다.

수치적 기울기 검증(Numerical Gradient Checking)은 직접 구현된 역전파 연산(Backward Operation)을 검증하는 데 사용할 수 있다. 개별 가중치 또는 입력 요소에 작은 섭동(Perturbation)을 적용하고, 그 결과로 발생하는 손실 함수(Loss Function)의 변화를 측정한다. 이러한 수치적 근사값(Numerical Approximation)을 해석적으로 계산된 기울기(Analytically Calculated Gradient)와 비교하면 인덱싱 오류(Indexing Errors), 잘못된 누적(Incorrect Accumulation), 구현상의 불일치(Inconsistencies)를 식별하는 데 도움이 된다.

순전파 연산(Forward Operation)의 검증에는 PyTorch 또는 TensorFlow와 같은 기존 딥러닝 프레임워크와의 비교가 포함되어야 한다. 동일한 입력 텐서, 커널 가중치, 편향 값, 스트라이드 설정(Stride Settings), 패딩 구성(Padding Configurations)은 적절한 부동소수점 허용 오차(Floating-Point Tolerance) 범위 내에서 수치적으로 동등한 출력(Numerically Equivalent Outputs)을 생성해야 한다. 이러한 비교는 텐서 배열 순서(Tensor Ordering) 또는 합성곱 계산(Convolutional Calculations)에서 발생하는 불일치를 식별하기 위한 신뢰할 수 있는 기준(Reference)을 제공한다.

추가적인 테스트(Additional Tests)는 경계 조건(Boundary Conditions), 비정사각형 입력 텐서(Non-Square Input Tensors), 여러 입력 채널(Multiple Input Channels), 여러 필터(Multiple Filters), 서로 다른 스트라이드 값, 다양한 패딩 구성을 검토해야 한다. 커널이 유효 입력 차원(Effective Input Dimensions)을 초과하는 경우와 같이 유효하지 않은 구성(Invalid Configurations)은 명시적으로 검출되어야 한다. 체계적인 테스트(Systematic Testing)는 일반적인 연산 조건과 예외적인 연산 조건(Exceptional Computational Conditions) 모두에서 구현이 일관되게 동작하도록 보장하는 데 도움이 된다.

처음부터 합성곱을 구현하는 과정은 매개변수 수(Parameter Count)와 연산 복잡도(Computational Complexity) 사이의 관계에 대한 이해도 제공한다. 표준 합성곱 계층은 편향을 제외하면 C_out × C_in × K_h × K_w개의 가중치를 필요로 한다. 그러나 곱셈-누산 연산(Multiply-Accumulate Operations)의 수는 추가적으로 배치 크기(Batch Size)와 출력 공간적 차원(Output Spatial Dimensions)에 따라 달라진다. 이는 상대적으로 작은 합성곱 모델(Convolutional Models)도 상당한 연산량(Substantial Computation)을 필요로 할 수 있는 이유를 보여준다.

궁극적으로 합성곱을 직접 구현하는 것은 지역적 가중 합산(Localized Weighted Summation)의 수학적 정의(Mathematical Definition)와 CNN 아키텍처의 실제 구현(Practical Implementation)을 연결한다. 공간적 인덱싱(Spatial Indexing), 채널 누적(Channel Accumulation), 매개변수 공유(Parameter Sharing), 텐서 할당(Tensor Allocation), 수치 최적화(Numerical Optimization)를 이해하는 것은 사용자 정의 합성곱 계층(Custom Convolutional Layers)의 개발, 프레임워크 동작(Framework Behavior)의 분석, 풀링 연산(Pooling Operations)의 구현, 더욱 발전된 시각적 특징 추출 메커니즘(Visual Feature Extraction Mechanisms)의 학습을 위한 기반을 확립한다.

## 01.05 Pooling Max Average Global [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

풀링(Pooling)은 특징 맵(Feature Maps) 내부의 공간적 정보(Spatial Information)를 요약하는 합성곱 신경망(Convolutional Neural Networks, CNNs)의 기본적인 연산이다. 일반적으로 학습 가능한 가중치(Trainable Weights)를 적용하여 시각적 패턴(Visual Patterns)을 추출하는 합성곱(Convolution)과 달리, 기존의 풀링은 선택된 영역에 대해 사전에 정의된 수학적 연산(Predefined Mathematical Operations)을 수행한다. 주요 목적은 공간적 차원(Spatial Dimensions)의 감소, 연산 요구사항(Computational Requirements)의 제어, 작은 공간적 변화(Spatial Variations)에 대한 허용 능력의 향상을 포함한다.

풀링은 합성곱 계층(Convolutional Layers) 또는 기타 선행 연산 단계(Preceding Computational Stages)에서 생성된 특징 맵에 대해 수행된다. 작은 공간적 윈도우(Spatial Window)가 입력 텐서(Input Tensor) 전체를 이동하면서 각각의 선택된 영역 내부에 존재하는 활성화 값(Activation Values)을 수집한다. 이러한 값은 하나의 대표 출력 값(Representative Output Value)으로 집계된다. 집계 방법(Aggregation Method)은 해당 연산이 지배적인 특징(Dominant Features), 평균 응답(Average Responses), 또는 더욱 광범위한 통계적 특성(Statistical Characteristics) 중 무엇을 강조하는지를 결정한다.

표준 풀링 연산(Standard Pooling Operations)은 일반적으로 각각의 입력 채널(Input Channel)에 대해 독립적으로 수행된다. 기존의 합성곱과 달리 풀링은 서로 다른 채널의 정보를 결합하거나 추가적인 학습된 특징 채널(Learned Feature Channels)을 도입하지 않는다. 따라서 64개의 채널을 포함하는 입력 텐서는 일반적으로 동일한 64개의 채널을 포함하는 출력 텐서(Output Tensor)를 생성하지만, 공간적 차원은 상당히 감소할 수 있다.

풀링의 공간적 동작(Spatial Behavior)은 윈도우 크기(Window Size), 스트라이드(Stride), 패딩(Padding)에 의해 제어된다. 일반적인 풀링 구성(Pooling Configurations)은 스트라이드 2와 2 × 2 윈도우를 사용하여 서로 중첩되지 않는 공간적 영역(Non-Overlapping Spatial Regions)을 생성한다. 이러한 구성은 높이와 너비가 짝수인 입력 특징 맵의 높이(Height)와 너비(Width)를 절반으로 감소시킨다. 결과적으로 전체 공간적 활성화 값(Spatial Activation Values)의 수는 원래 수의 약 4분의 1이 된다.

예를 들어, 64 × 224 × 224 차원을 가진 특징 텐서(Feature Tensor)에 스트라이드 2의 2 × 2 풀링 연산을 적용하면 64 × 112 × 112 차원을 가진 출력 텐서가 생성된다. 채널 수(Number of Channels)는 변경되지 않지만 공간 해상도(Spatial Resolution)는 상당히 감소한다. 따라서 후속 합성곱 계층(Subsequent Convolutional Layers)은 결과 텐서를 훨씬 낮은 연산 요구사항과 메모리 요구사항(Memory Requirements)으로 처리할 수 있다.

최대 풀링(Max Pooling)은 CNN 아키텍처(CNN Architectures)에서 가장 널리 알려진 풀링 연산 중 하나이다. 최대 풀링은 각각의 풀링 윈도우(Pooling Window) 내부에서 가장 큰 활성화 값을 선택하고 나머지 값을 제거한다. 이러한 연산은 가장 강한 지역적 특징 응답(Strongest Local Feature Response)을 강조하여, 선택된 공간적 영역 내부에서 정확한 위치가 약간 변화하더라도 신경망이 두드러진 시각적 패턴(Prominent Visual Patterns)의 존재에 대한 증거를 유지할 수 있도록 한다.

1, 3, 2, 8의 활성화 값을 포함하는 2 × 2 풀링 윈도우를 고려할 수 있다. 최대 풀링은 해당 영역 내부에서 가장 큰 활성화 값이 8이므로 출력 값(Output Value)으로 8을 생성한다. 윈도우가 다른 공간적 위치(Spatial Position)로 이동하면 동일한 최댓값 선택 연산(Maximum-Selection Operation)이 반복된다. 결과적으로 생성된 특징 맵은 입력 텐서 전체에 분포하는 가장 강한 지역적 응답(Strongest Local Responses)을 나타낸다.

최대 풀링은 강한 특징 활성화 값(Strong Feature Activations)이 의미 있는 시각적 특성(Meaningful Visual Characteristics)의 존재를 나타내는 경우 특히 유용하다. 예를 들어, 에지(Edge)를 인식하도록 학습된 합성곱 필터(Convolutional Filter)는 객체 경계(Object Boundary) 주변에서 강한 활성화 값을 생성할 수 있다. 최대 풀링은 특징 맵의 공간 해상도를 감소시키면서 이러한 활성화 값을 보존할 수 있으며, 이를 통해 정확한 원본 좌표(Original Coordinates)를 유지하지 않고도 검출된 구조(Detected Structure)의 존재에 대한 증거를 유지할 수 있다.

최대 풀링의 중요한 특성은 작은 공간적 이동(Spatial Translations)에 대해 제한적인 허용 능력(Limited Tolerance)을 제공한다는 것이다. 강하게 활성화된 특징(Strongly Activated Feature)이 동일한 풀링 윈도우 내부에서 이동하면 최댓값(Maximum Value)은 변경되지 않을 수 있다. 그러나 이러한 특성이 완전한 이동 불변성(Complete Translation Invariance)을 보장하는 것은 아니다. 특히 풀링 스트라이드(Pooling Stride)가 상대적으로 큰 경우 풀링 경계(Pooling Boundaries)를 가로지르는 이동은 서로 다른 출력 응답(Output Responses)을 생성할 수 있다.

최대 풀링은 각각의 영역 내부에서 가장 큰 활성화 값을 제외한 모든 값을 제거함으로써 한계를 발생시킬 수도 있다. 더 강한 인접 응답(Neighboring Responses)이 풀링 윈도우를 지배하면 약하지만 의미 있는 특징(Weak but Meaningful Features)이 제거될 수 있다. 이러한 동작은 작은 객체(Small Objects), 미묘한 텍스처(Subtle Textures), 낮은 대비의 경계(Low-Contrast Boundaries), 또는 단일 지배적 활성화 값(Dominant Activation)으로 충분히 표현할 수 없는 분산된 시각적 증거(Distributed Visual Evidence)를 포함하는 응용 분야에서 문제가 될 수 있다.

평균 풀링(Average Pooling)은 각각의 풀링 윈도우 내부에 존재하는 활성화 값의 산술 평균(Arithmetic Mean)을 계산함으로써 대안적인 집계 메커니즘(Alternative Aggregation Mechanism)을 제공한다. 평균 풀링은 가장 강한 응답만을 유지하는 대신 선택된 영역 내부의 모든 요소로부터 발생하는 기여도(Contributions)를 통합한다. 결과적으로 생성된 출력은 가장 두드러진 개별 특징(Individual Feature)이 아니라 지역적 이웃 영역(Local Neighborhood)의 전반적인 활성화 강도(Overall Activation Intensity)를 나타낸다.

예를 들어, 1, 3, 2, 8의 활성화 값을 포함하는 2 × 2 영역에 평균 풀링을 적용하면 3.5의 출력 값이 생성된다. 가장 강한 활성화 값은 8이지만, 평균값(Average Value)은 네 개의 요소 전체에서 발생하는 결합된 기여도(Combined Contribution)를 반영한다. 이러한 집계(Aggregation)는 지역적 정보(Local Information)에 대해 더욱 분산된 표현(Distributed Representation)을 생성하며, 고립된 극단적 활성화 값(Isolated Extreme Activation Values)의 영향을 감소시킨다.

평균 풀링은 고전적 이미지 처리(Classical Image Processing)의 지역적 평활화 연산(Local Smoothing Operations)과 밀접하게 관련되어 있다. 인접한 활성화 값(Neighboring Activation Values)을 평균화함으로써 고주파 변화(High-Frequency Variations)를 감소시키고 더욱 완만한 공간적 전이(Gradual Spatial Transitions)를 생성할 수 있다. 그러나 과도한 평균화(Excessive Averaging)는 중요한 에지(Edges), 경계(Boundaries), 특징적인 응답(Distinctive Feature Responses)을 약화시킬 수 있다. 따라서 평균 풀링의 효과는 목표 작업(Target Task)이 지배적인 활성화 값 또는 분산된 공간적 정보(Distributed Spatial Information)의 보존 중 어느 쪽에서 더 많은 이점을 얻는지에 따라 달라진다.

최대 풀링과 평균 풀링의 차이는 의미 있는 특징 표현(Meaningful Feature Representations)에 대한 서로 다른 가정(Assumptions)을 반영한다. 최대 풀링은 특정 특징이 해당 영역 내부에 강하게 존재하는지를 강조하는 반면, 평균 풀링은 해당 영역 전체에 걸친 특징의 전반적인 강도(Overall Strength)를 설명한다. 어느 연산도 모든 상황에서 보편적으로 우수하지 않으며, 각 연산의 적합성(Suitability)은 학습된 표현(Learned Representations)의 특성과 의도된 응용 분야(Intended Application)에 따라 달라진다.

최대 풀링과 평균 풀링은 모두 비교적 단순한 수치적 절차(Numerical Procedures)를 사용하여 구현할 수 있다. 처음부터의 구현(From-Scratch Implementation)은 출력 텐서의 공간적 위치를 순회하고, 이에 대응하는 입력 윈도우(Input Window)를 추출한 후, 최댓값 연산(Maximum Operation) 또는 평균값 연산(Mean Operation)을 적용한다. 추가적인 반복문(Additional Loops)은 합성곱 연산을 위해 확립된 텐서 규약(Tensor Conventions)에 따라 여러 채널(Multiple Channels)과 배치 샘플(Batch Samples)을 독립적으로 처리할 수 있다.

표준 합성곱 계층(Standard Convolutional Layers)과 달리 기존의 최대 풀링과 평균 풀링은 학습 가능한 가중치 또는 편향 매개변수(Bias Parameters)를 포함하지 않는다. 이러한 연산의 동작은 풀링 윈도우 차원(Pooling Window Dimensions), 스트라이드(Stride), 패딩(Padding)과 같은 사전에 정의된 구성(Predefined Configurations)에 의해 결정된다. 그럼에도 불구하고 풀링은 후속 계층(Subsequent Layers)에서 사용할 수 있는 정보를 변경하고 역전파(Backpropagation) 과정에서 기울기(Gradients)가 공간적 영역을 통해 어떻게 전달되는지를 결정하기 때문에 학습 과정(Learning Process)에 영향을 미친다.

최대 풀링의 역전파 단계(Backward Pass)에서는 입력되는 기울기(Incoming Gradient)가 순전파 단계(Forward Pass)에서 최댓값으로 선택된 입력 요소(Input Element)로 전달된다. 풀링 윈도우 내부의 다른 요소들은 일반적으로 해당 출력 활성화 값으로부터 0의 기울기 기여도(Gradient Contribution)를 받는다. 따라서 구현에서는 신경망 학습(Neural Network Training) 과정에서 효율적인 기울기 전파(Gradient Propagation)를 지원하기 위해 선택된 최댓값의 위치(Location of the Selected Maximum)를 저장하는 경우가 많다.

평균 풀링은 계산된 평균값에 기여한 입력 요소 전체에 입력되는 기울기를 분배한다. 네 개의 유효한 요소(Valid Elements)를 포함하는 2 × 2 풀링 윈도우의 경우 각각의 요소는 입력되는 기울기의 4분의 1을 전달받는다. 풀링 윈도우가 서로 중첩되는 경우 여러 출력 위치(Output Positions)에서 발생하는 기울기 기여도를 누적(Accumulation)해야 한다. 이러한 동작은 최대 풀링과 관련된 선택적 기울기 전파(Selective Gradient Propagation)와 근본적으로 다르다.

패딩(Padding)은 특징 맵 경계(Feature Map Boundaries) 주변에서 풀링 연산을 구현할 때 추가적인 고려사항(Additional Considerations)을 도입한다. 최대 풀링의 경우 인공적인 값(Artificial Values)이 잘못하여 최대 활성화 값(Maximum Activations)으로 선택되지 않도록 패딩 위치(Padded Positions)를 음의 무한대(Negative Infinity)로 처리할 수 있다. 평균 풀링의 경우 패딩 요소(Padded Elements)를 평균 계산의 분모(Averaging Denominator)에 포함할 것인지 결정해야 한다. 서로 다른 규약(Conventions)은 경계 주변에서 서로 다른 수치적 응답(Numerical Responses)을 생성할 수 있다.

전역 풀링(Global Pooling)은 작은 지역적 윈도우(Local Windows) 내부가 아니라 각각의 특징 맵 전체 공간적 범위(Entire Spatial Extent)에 대해 연산을 수행함으로써 공간적 집계(Spatial Aggregation)의 개념을 확장한다. 전역 풀링 연산은 C × H × W 차원을 가진 입력 텐서를 채널마다 하나의 집계된 값(Aggregated Value)을 포함하는 표현으로 변환한다. 이러한 변환은 채널 수준의 정보(Channel-Level Information)를 보존하면서 명시적인 공간적 차원(Explicit Spatial Dimensions)을 제거한다.

전역 평균 풀링(Global Average Pooling, GAP)은 각각의 특징 채널(Feature Channel) 내부에 존재하는 모든 공간적 활성화 값의 산술 평균을 계산한다. 예를 들어, 7 × 7의 공간적 차원을 가진 512개의 채널을 포함하는 입력 특징 텐서는 512개의 값을 포함하는 벡터(Vector)로 변환된다. 각각의 값은 전체 49개의 공간적 위치에 걸쳐 해당 특징 채널의 전반적인 활성화 강도(Overall Activation Strength)를 요약한다.

전역 최대 풀링(Global Max Pooling, GMP)은 각각의 특징 채널 전체 공간적 범위에서 가장 큰 활성화 값을 선택한다. 학습된 특징(Learned Feature)의 평균적인 존재 정도(Average Presence)를 측정하는 대신 공간적 위치와 관계없이 가장 강한 응답(Strongest Response)을 식별한다. 이러한 접근법은 특징적인 시각적 패턴(Distinctive Visual Pattern)의 존재 여부가 해당 패턴의 공간적 분포(Spatial Distribution) 또는 발생 빈도(Frequency of Occurrence)보다 중요한 경우 유용할 수 있다.

전역 평균 풀링은 완전 연결 분류 계층(Fully Connected Classification Layers) 이전에 대규모 특징 맵(Large Feature Maps)을 평탄화(Flattening)하는 방식에 대한 대안을 제공하기 때문에 중요한 아키텍처 기법(Architectural Technique)이 되었다. 512 × 7 × 7 특징 텐서를 평탄화하면 25,088개의 수치 값(Numerical Values)이 생성되는 반면, 전역 평균 풀링은 512개의 값만을 생성한다. 이러한 감소는 후속 분류 계층(Subsequent Classification Layers)에서 학습 가능한 매개변수의 수를 상당히 감소시킬 수 있다.

GoogLeNet, ResNet, MobileNet과 같은 아키텍처는 합성곱 특징 추출 단계(Convolutional Feature Extraction Stages)와 최종 예측 계층(Final Prediction Layers)을 연결하기 위해 전역 평균 풀링을 활용한다. 공간적 응답(Spatial Responses)을 압축된 채널 수준 표현(Compact Channel-Level Representations)으로 집계함으로써 이러한 아키텍처는 매개변수 요구사항(Parameter Requirements)을 감소시키고 더욱 효율적인 분류(Efficient Classification)를 지원한다. 또한 선행 신경망 구성 요소(Preceding Network Components)가 가변적인 공간적 차원(Variable Spatial Dimensions)을 지원하는 경우 전역 풀링은 서로 다른 입력 해상도(Varying Input Resolutions)를 수용할 수 있다.

적응형 풀링(Adaptive Pooling)은 서로 다른 차원을 가진 입력으로부터 사전에 정의된 출력 공간 크기(Predefined Output Spatial Size)를 생성함으로써 추가적인 유연성(Flexibility)을 제공한다. 고정된 풀링 윈도우(Fixed Pooling Window)와 스트라이드를 요구하는 대신 적응형 풀링은 입력 형태(Input Shape)와 원하는 출력 형태(Desired Output Shape)에 따라 적절한 집계 영역(Aggregation Regions)을 결정한다. 출력 크기가 1 × 1인 적응형 평균 풀링(Adaptive Average Pooling)은 현대적인 딥러닝 프레임워크(Modern Deep Learning Frameworks)에서 전역 평균 풀링을 구현하기 위해 일반적으로 사용된다.

풀링은 공간 해상도를 점진적으로 감소시키면서 심층 계층(Deeper Layers)이 원본 이미지(Original Image)의 더 넓은 영역으로부터 정보를 통합할 수 있도록 함으로써 CNN 표현(CNN Representations)의 계층적 구성(Hierarchical Organization)에 기여한다. 초기 특징 맵(Early Feature Maps)은 일반적으로 세밀한 공간적 패턴(Detailed Spatial Patterns)을 보존하는 반면, 심층 표현(Deeper Representations)은 더욱 추상적인 특성(Abstract Characteristics)을 강조한다. 따라서 풀링은 수용 영역(Receptive Field)뿐만 아니라 공간적 세부 정보(Spatial Detail)와 의미적 추상화(Semantic Abstraction) 사이의 균형에도 영향을 미친다.

현대적인 CNN 아키텍처(Modern CNN Architectures)는 공간적 다운샘플링(Spatial Downsampling)을 위해 항상 별도의 풀링 계층(Separate Pooling Layers)에 의존하지는 않는다. 스트라이드 합성곱(Strided Convolution)은 단일 연산 내부에서 학습 기반 특징 추출(Learned Feature Extraction)과 공간적 축소(Spatial Reduction)를 동시에 수행할 수 있다. 기존의 풀링과 달리 스트라이드 합성곱은 학습 가능한 가중치를 포함하며, 다운샘플링 과정에서 정보를 어떻게 결합해야 하는지를 학습할 수 있다. 이러한 접근법 사이의 선택은 아키텍처 목표(Architectural Objectives), 연산 제약조건(Computational Constraints), 정보 보존 요구사항(Information Preservation Requirements)에 따라 달라진다.

풀링 또는 스트라이드 합성곱을 통한 공간적 다운샘플링은 고주파 특징 변화(High-Frequency Feature Variations)가 불충분한 공간 해상도에서 샘플링되는 경우 앨리어싱(Aliasing)을 발생시킬 수 있다. 앨리어싱 방지 풀링(Anti-Aliased Pooling)은 공간적 축소 이전에 저역 통과 필터링(Low-Pass Filtering)을 적용함으로써 이러한 한계를 해결한다. 이러한 기법은 작은 입력 이동(Small Input Translations)에 대한 일관성(Consistency)을 향상시킬 수 있지만, 추가적인 연산(Additional Computational Operations)을 도입하고 미세한 시각적 세부 정보(Fine Visual Details)의 보존 방식에 변화를 줄 수 있다.

이미지 분류(Image Classification)에서 풀링은 최종 예측(Final Prediction)이 의미적 특징(Semantic Features)의 정확한 공간적 좌표보다 해당 특징의 존재 여부에 더 크게 의존하는 경우가 많기 때문에 특히 유용하다. 전역 풀링은 분류 헤드(Classification Heads)에 적합한 압축된 표현(Compact Representations)을 제공한다. 반면 객체 검출(Object Detection)과 의미적 분할(Semantic Segmentation)은 정확한 공간적 정보(Accurate Spatial Information)를 필요로 하므로 과도한 풀링(Excessive Pooling)은 위치 추정 정확도(Localization Accuracy)와 경계 복원(Boundary Reconstruction)에 부정적인 영향을 미칠 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)과 로봇 인지(Robotic Perception)는 풀링 구성에 대한 신중한 고려를 필요로 한다. 작은 제조 결함(Small Manufacturing Defects), 좁은 구조적 경계(Narrow Structural Boundaries), 원거리 객체(Distant Objects)는 과도하게 다운샘플링된 특징 맵(Excessively Downsampled Feature Maps)에서 사라질 수 있다. 반대로 자원이 제한된 엣지 장치(Resource-Constrained Edge Devices)는 감소된 활성화 메모리(Activation Memory)와 연산 작업량(Computational Workloads)으로부터 이점을 얻을 수 있다. 따라서 풀링 전략(Pooling Strategies)은 시각적 정확도 요구사항(Visual Accuracy Requirements)과 실제 하드웨어 제약조건(Practical Hardware Limitations)을 모두 반영해야 한다.

궁극적으로 최대 풀링(Max Pooling), 평균 풀링(Average Pooling), 전역 풀링(Global Pooling)은 CNN 내부에서 공간적 정보 집계(Spatial Information Aggregation)를 위한 상호 보완적인 메커니즘(Complementary Mechanisms)을 제공한다. 최대 풀링은 지배적인 지역적 응답(Dominant Local Responses)을 보존하고, 평균 풀링은 분산된 활성화 패턴(Distributed Activation Patterns)을 요약하며, 전역 풀링은 공간적 특징 맵(Spatial Feature Maps)을 압축된 채널 수준 표현(Compact Channel-Level Representations)으로 변환한다. 이러한 연산의 연산적 동작(Computational Behavior), 기울기 전파(Gradient Propagation), 정보 손실(Information Loss)을 이해하는 것은 수용 영역(Receptive Fields), 특징 맵(Feature Maps), 효율적인 CNN 아키텍처(Efficient CNN Architectures)를 학습하기 위한 기반을 확립한다.

## 01.06 Receptive Field

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

수용 영역(Receptive Field)은 특정 출력 활성화 값(Output Activation)에 영향을 미칠 수 있는 입력 텐서(Input Tensor)의 공간적 영역(Spatial Region)을 설명하는 합성곱 신경망(Convolutional Neural Networks, CNNs)의 기본적인 개념이다. 수용 영역은 뉴런(Neuron)이 응답(Response)을 생성할 때 얼마나 많은 시각적 정보(Visual Information)에 접근할 수 있는지를 결정한다. 수용 영역을 이해하는 것은 CNN이 지역적 픽셀 정보(Localized Pixel Information)를 점차 복잡하고 문맥을 인식하는 특징 표현(Context-Aware Feature Representations)으로 변환하는 방식을 분석하는 데 필수적이다.

기존의 완전 연결 신경망(Fully Connected Neural Network)에서 계층 내부의 각 뉴런은 이전 계층(Preceding Layer)의 모든 활성화 값(Activations)으로부터 정보를 전달받는다. 반면 합성곱 계층(Convolutional Layers)은 각각의 출력 활성화 값을 특정 이웃 영역(Neighborhood)으로 제한함으로써 지역적 연결성(Local Connectivity)을 형성한다. 이러한 지역적 연산 구조(Localized Computational Structure)는 CNN이 고차원 이미지(High-Dimensional Images)를 처리하는 데 필요한 학습 가능한 매개변수(Trainable Parameters)의 수를 감소시키면서 공간적 관계(Spatial Relationships)를 활용할 수 있도록 한다.

개별 합성곱 연산(Convolutional Operation)의 수용 영역은 초기에는 커널(Kernel)의 공간적 차원(Spatial Dimensions)에 의해 결정된다. 예를 들어, 팽창률(Dilation)이 1인 표준 3 × 3 합성곱은 입력 특징 맵(Input Feature Map) 내부의 아홉 개 공간적 위치(Spatial Positions)를 분석한다. 따라서 각각의 출력 활성화 값은 이전 계층 내부의 3 × 3 이웃 영역에 직접적으로 의존하지만, 원본 이미지(Original Image)를 기준으로 하는 수용 영역은 훨씬 더 클 수 있다.

여러 합성곱 계층을 연속적으로 쌓는 경우 지역적 수용 영역(Local Receptive Field)과 누적 수용 영역(Cumulative Receptive Field) 사이의 구분이 중요해진다. 심층 계층(Deeper Layer)의 활성화 값은 이전 계층의 인접한 활성화 값(Neighboring Activations)으로부터 정보를 전달받으며, 각각의 활성화 값은 이미 원본 입력(Original Input)의 특정 영역을 표현하고 있다. 결과적으로 연속적인 합성곱 연산(Successive Convolutional Operations)은 심층 뉴런(Deeper Neurons)이 사용할 수 있는 정보의 공간적 범위(Spatial Extent)를 점진적으로 확장한다.

각각 스트라이드(Stride)와 팽창률(Dilation)이 모두 1인 3 × 3 커널을 사용하는 두 개의 연속적인 합성곱 계층을 고려할 수 있다. 첫 번째 계층의 활성화 값은 원본 이미지를 기준으로 3 × 3의 수용 영역을 가진다. 두 번째 계층의 활성화 값은 첫 번째 계층의 인접한 아홉 개 활성화 값으로부터 정보를 결합하여 5 × 5의 이론적 수용 영역(Theoretical Receptive Field)을 형성한다. 세 번째 동일한 계층을 추가하면 이러한 수용 영역은 7 × 7로 확장된다.

이러한 점진적 확장(Progressive Expansion)은 CNN 아키텍처(CNN Architectures)가 대형 합성곱 커널(Large Convolutional Kernels)에만 의존하지 않고도 넓은 수용 영역을 확보할 수 있는 이유를 보여준다. 여러 개의 작은 커널(Small Kernels)은 중간 비선형 변환(Intermediate Nonlinear Transformations)을 도입하면서 더욱 광범위한 공간적 관계를 집합적으로 포착할 수 있다. 채널 차원(Channel Dimensions)이 일정하게 유지되는 경우 작은 커널을 연속적으로 쌓는 방식은 동일한 수용 영역을 가진 단일 합성곱과 비교하여 매개변수 요구사항(Parameter Requirements)을 감소시킬 수도 있다.

수용 영역 계산(Receptive Field Calculations)은 커널 크기(Kernel Size), 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation), 연속적인 계층의 배치(Arrangement of Successive Layers)를 고려해야 한다. 이러한 매개변수는 원본 입력의 어떤 위치가 특정 활성화 값에 영향을 미칠 수 있는지를 공동으로 결정한다. 커널 크기는 개별 연산이 분석하는 지역적 이웃 영역(Local Neighborhood)을 직접적으로 제어하는 반면, 스트라이드와 팽창률은 신경망 전체에서 누적 수용 영역이 얼마나 빠르게 확장되는지에 영향을 미친다.

수용 영역을 계산하는 데 유용한 수치적 개념은 점프(Jump)라고도 불리는 유효 스트라이드(Effective Stride)이다. 유효 스트라이드는 인접한 특징 맵 활성화 값(Adjacent Feature Map Activations)을 원본 입력 좌표계(Original Input Coordinate System)에 투영했을 때 나타나는 위치 사이의 거리를 의미한다. 입력 계층(Input Layer)에서 이러한 거리는 하나의 픽셀(Pixel)이다. 스트라이드가 2인 합성곱 또는 풀링 연산(Pooling Operation)을 수행한 이후에는 인접한 출력 활성화 값이 원본 입력에서 두 개의 픽셀만큼 떨어진 위치에 대응한다.

유효 스트라이드는 연속적인 계층 전체에 걸쳐 곱셈 방식(Multiplicative Manner)으로 증가한다. 예를 들어, 스트라이드가 2인 두 개의 연속적인 연산(Consecutive Operations)은 원본 입력을 기준으로 4의 유효 스트라이드를 생성한다. 이러한 관계는 후속 합성곱(Subsequent Convolution)이 점차 더 멀리 떨어진 입력 위치를 표현하는 인접 활성화 값을 분석하기 때문에 중요하다. 이를 통해 심층 계층은 더욱 광범위한 공간적 영역(Broader Spatial Regions)을 포괄할 수 있다.

이론적 수용 영역(Theoretical Receptive Field)은 이전 계층의 수용 영역과 유효 스트라이드를 사용하여 재귀적으로(Recursively) 계산할 수 있다. R이 이전 수용 영역(Previous Receptive Field), J가 이전 유효 스트라이드(Previous Effective Stride), K가 현재 커널 크기(Current Kernel Size)를 나타내는 경우, 팽창률이 1일 때 새로운 수용 영역(New Receptive Field)은 R + (K − 1) × J로 계산된다. 새로운 유효 스트라이드(New Effective Stride)는 J에 현재 스트라이드(Current Stride)를 곱하여 획득한다.

예를 들어, 스트라이드 1의 3 × 3 합성곱, 스트라이드 2의 2 × 2 풀링 연산, 스트라이드 1의 또 다른 3 × 3 합성곱으로 구성된 신경망을 고려할 수 있다. 수용 영역은 첫 번째 합성곱 이후 1에서 3으로 증가하고, 풀링 이후 3에서 4로 증가하며, 두 번째 합성곱 이후 4에서 8로 증가한다. 따라서 최종 이론적 수용 영역(Final Theoretical Receptive Field)은 8 × 8이 된다.

풀링 연산(Pooling Operations)은 기존의 풀링이 학습 가능한 매개변수를 포함하지 않더라도 수용 영역 확장(Receptive Field Expansion)에 기여한다. 풀링 윈도우(Pooling Window)는 인접한 특징 활성화 값(Neighboring Feature Activations)으로부터 정보를 집계하여 각각의 출력이 표현하는 공간적 영역을 증가시킨다. 풀링이 다운샘플링(Downsampling)도 수행하는 경우 유효 스트라이드가 증가하며, 이로 인해 후속 합성곱 계층의 수용 영역은 원본 이미지를 기준으로 더욱 빠르게 확장된다.

최대 풀링(Max Pooling)과 평균 풀링(Average Pooling)은 유사한 기하학적 메커니즘(Geometric Mechanisms)을 통해 수용 영역에 영향을 미치지만, 정보를 집계하는 방식은 서로 다르다. 최대 풀링은 특정 영역 내부에서 가장 강한 활성화 값(Strongest Activation)을 선택하는 반면, 평균 풀링은 모든 유효한 요소(Valid Elements)의 기여도(Contributions)를 결합한다. 두 연산의 이론적 수용 영역 크기(Theoretical Receptive Field Sizes)는 동일할 수 있지만, 이러한 연산을 통해 실제로 전달되는 정보와 결과적인 기울기 분포(Gradient Distributions)는 상당히 다를 수 있다.

패딩(Padding)은 수용 영역의 공간적 정렬(Spatial Alignment)에 영향을 미치며 합성곱 연산이 입력 경계(Input Boundaries)와 상호작용하는 방식을 결정한다. 고정된 커널, 스트라이드, 팽창률 구성에서 패딩은 이론적 수용 영역의 크기를 직접적으로 변경하지 않지만, 원본 이미지에 대한 수용 영역의 위치(Location)를 변경한다. 경계 주변에서는 이론적 수용 영역의 일부가 유효한 입력 픽셀(Valid Input Pixels)의 외부까지 확장될 수 있다.

제로 패딩(Zero Padding)은 원본 입력 영역(Original Input Region)의 외부에 인공적인 값(Artificial Values)을 도입한다. 이는 경계 활성화 값(Boundary Activations)이 중앙 부근에 위치한 활성화 값보다 더 적은 실제 이미지 픽셀(Genuine Image Pixels)에 의존할 수 있음을 의미한다. 반사 패딩(Reflection Padding)과 복제 패딩(Replication Padding)은 대안적인 경계 조건(Alternative Boundary Conditions)을 도입한다. 이러한 차이는 이미지 가장자리 주변의 특징 추출(Feature Extraction)에 영향을 미칠 수 있으며, 특히 정확한 경계 복원(Accurate Boundary Reconstruction) 또는 일관된 공간적 예측(Consistent Spatial Predictions)이 필요한 응용 분야에서 중요하다.

팽창 합성곱(Dilated Convolution)은 학습 가능한 가중치의 수를 비례적으로 증가시키지 않고 수용 영역을 확장하기 위한 추가적인 메커니즘을 제공한다. 팽창률(Dilation)은 인접한 커널 요소(Adjacent Kernel Elements) 사이에 간격(Spacing)을 도입하여 합성곱이 더욱 넓은 공간적 영역을 샘플링(Sampling)할 수 있도록 한다. 유효 커널 크기(Effective Kernel Size)는 D × (K − 1) + 1로 계산되며, 여기서 D는 팽창률(Dilation Rate), K는 원래 커널 크기(Original Kernel Size)를 나타낸다.

예를 들어, 팽창률이 2인 3 × 3 합성곱은 입력 채널(Input Channel)마다 아홉 개의 공간적 가중치(Spatial Weights)만을 유지하면서 5 × 5의 유효 공간적 범위(Effective Spatial Extent)를 가진다. 팽창률을 3으로 증가시키면 유효 범위는 7 × 7로 확장된다. 그러나 커널은 이러한 영역 내부에서 선택된 위치(Selected Positions)만을 샘플링하므로, 수용 영역 크기의 증가가 반드시 밀집된 공간적 포괄 범위(Dense Spatial Coverage)를 의미하는 것은 아니다.

팽창 합성곱은 추가적인 다운샘플링을 통해 특징 맵 해상도(Feature Map Resolution)를 감소시키지 않고도 문맥적 포괄 범위(Contextual Coverage)를 확장할 수 있기 때문에 의미적 분할(Semantic Segmentation)과 기타 밀집 예측 작업(Dense Prediction Tasks)에서 특히 유용하다. 그럼에도 불구하고 동일한 팽창률을 반복적으로 적용하면 격자 아티팩트(Gridding Artifacts)라고 알려진 불연속적인 샘플링 패턴(Discontinuous Sampling Patterns)이 발생할 수 있다. 서로 다른 팽창률 구성(Dilation Configurations)을 결합하면 공간적 포괄 범위와 문맥적 통합(Contextual Integration)을 향상시키는 데 도움이 될 수 있다.

이론적 수용 영역(Theoretical Receptive Field)은 신경망 아키텍처(Network Architecture)에 따라 특정 활성화 값에 잠재적으로 영향을 미칠 수 있는 원본 입력의 최대 공간적 범위(Maximum Spatial Extent)를 설명한다. 그러나 이러한 영역 내부의 모든 입력 위치(Input Positions)가 반드시 최종 응답(Final Response)에 동일하게 기여하는 것은 아니다. 학습된 가중치(Learned Weights), 비선형 활성화 함수(Nonlinear Activation Functions), 풀링 선택 결과(Pooling Decisions), 연산 경로(Computational Pathways)는 개별 입력 요소(Individual Input Elements)의 실제 영향력(Actual Influence)을 결정한다.

유효 수용 영역(Effective Receptive Field)은 특정 출력 활성화 값에 가장 크게 기여하는 입력 영역을 설명한다. 많은 CNN 아키텍처에서 유효 수용 영역은 이론적 수용 영역의 일부만을 차지한다. 정보가 서로 다른 수의 연산 경로(Computational Pathways)를 통해 전파되기 때문에 중앙 주변에 위치한 입력 요소는 외부 경계(Outer Boundaries) 주변에 위치한 입력 요소보다 더 강한 영향력(Stronger Influence)을 발휘하는 경우가 많다.

유효 수용 영역은 선택된 출력 활성화 값(Selected Output Activation)에 대해 원본 입력 텐서에 대한 기울기(Gradient)를 계산함으로써 분석할 수 있다. 더 큰 기울기 크기(Gradient Magnitudes)는 선택된 활성화 값이 지역적으로 더욱 민감하게 반응하는 입력 위치를 나타낸다. 이러한 기울기 기반 분석(Gradient-Based Analysis)은 아키텍처 기반 수용 영역 계산(Architectural Receptive Field Calculations)에만 의존하는 대신 학습된 신경망(Trained Network)이 사용 가능한 공간적 정보를 실제로 어떻게 활용하는지에 대한 이해를 제공한다.

이론적 수용 영역과 유효 수용 영역 사이의 관계는 서로 다른 크기의 객체(Objects of Different Sizes)를 처리하는 신경망을 설계할 때 중요하다. 신경망은 전체 객체(Entire Object)를 포괄할 수 있을 만큼 충분히 큰 이론적 수용 영역을 가지면서도 유효 응답(Effective Response)의 대부분을 더 작은 영역에 집중시킬 수 있다. 따라서 아키텍처의 포괄 범위(Architectural Coverage)만으로는 신경망이 모든 관련 문맥 정보(Relevant Contextual Information)를 성공적으로 통합할 수 있음을 보장하지 않는다.

CNN의 초기 계층(Early CNN Layers)은 일반적으로 상대적으로 작은 수용 영역을 가지므로 에지(Edges), 모서리(Corners), 텍스처(Textures)와 같은 지역적 시각 구조(Localized Visual Structures)를 추출하는 데 적합하다. 중간 계층(Intermediate Layers)은 더 큰 수용 영역을 가지며 이러한 기본적인 패턴(Elementary Patterns)을 더욱 복잡한 구조(Complex Structures)로 결합할 수 있다. 심층 계층은 더욱 광범위한 영역에 걸쳐 정보를 통합하여 객체 구성 요소(Object Components), 완전한 객체(Complete Objects), 의미적 관계(Semantic Relationships)의 인식을 지원한다.

이미지 분류(Image Classification)에서 충분히 넓은 수용 영역은 심층 특징(Deeper Features)이 여러 객체 구성 요소와 주변 문맥 영역(Surrounding Contextual Regions)으로부터 정보를 통합할 수 있도록 한다. 이후 전역 평균 풀링(Global Average Pooling, GAP)은 공간적 활성화 값(Spatial Activations)을 채널 수준 표현(Channel-Level Representations)으로 집계한다. 그러나 지역적 특징 추출(Local Feature Extraction)은 여전히 해당 수용 영역에 의해 제한되므로, 전역 풀링(Global Pooling)이 반드시 모든 선행 활성화 값이 이미 완전한 이미지 수준의 문맥(Complete Image-Level Context)을 포착했음을 의미하는 것은 아니다.

객체 검출(Object Detection)은 서로 다른 공간적 스케일(Spatial Scales)에서 나타나는 객체를 수용할 수 있는 수용 영역을 필요로 한다. 작은 객체(Small Objects)는 세밀한 지역적 정보를 포함하는 고해상도 특징 맵(High-Resolution Feature Maps)으로부터 이점을 얻는 반면, 큰 객체(Large Objects)는 더욱 광범위한 문맥적 포괄 범위를 필요로 하는 경우가 많다. 특징 피라미드 아키텍처(Feature Pyramid Architectures)는 서로 다른 공간 해상도(Spatial Resolutions)와 수용 영역 특성(Receptive Field Characteristics)을 가진 여러 신경망 단계(Network Stages)의 표현을 결합함으로써 이러한 요구사항을 해결한다.

의미적 분할(Semantic Segmentation)은 광범위한 문맥 정보(Extensive Contextual Information)와 정확한 공간적 위치 추정(Accurate Spatial Localization)을 모두 필요로 한다. 넓은 수용 영역은 주변 구조(Surrounding Structures)를 통합하여 시각적으로 유사한 영역(Visually Similar Regions)을 구분하는 데 도움이 되는 반면, 고해상도 특징 맵은 정밀한 경계 예측(Precise Boundary Prediction)을 지원한다. 인코더-디코더 아키텍처(Encoder-Decoder Architectures), 건너뛰기 연결(Skip Connections), 팽창 합성곱(Dilated Convolution), 다중 스케일 특징 통합(Multiscale Feature Integration)은 이러한 상호 보완적인 요구사항(Complementary Requirements) 사이의 균형을 유지하기 위해 자주 사용된다.

잔차 연결(Residual Connections)과 병렬 연산 분기(Parallel Computational Branches)는 수용 영역 분석(Receptive Field Analysis)에 추가적인 복잡성(Complexity)을 도입한다. 신경망 내부의 서로 다른 경로(Pathways)는 결합되기 전에 서로 다른 수용 영역 크기를 가진 특징을 생성할 수 있다. 결과적으로 생성된 표현은 더 짧은 연산 경로(Shorter Computational Paths)에서 획득한 지역적 정보와 더 깊은 경로(Deeper Paths)에서 획득한 광범위한 문맥 정보를 통합할 수 있으며, 이를 통해 더욱 유연한 특징 추출(Flexible Feature Extraction)을 지원한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 수용 영역 설계(Receptive Field Design)는 목표 객체(Target Objects)와 결함(Defects)의 물리적 크기(Physical Dimensions)를 반영해야 한다. 미세한 표면 이상(Microscopic Surface Abnormalities)을 검출하려면 세밀한 공간적 정보(Fine Spatial Details)의 보존이 필요할 수 있는 반면, 구조적 변형(Structural Deformation) 또는 잘못된 조립(Incorrect Assembly)을 식별하려면 더욱 광범위한 문맥 정보가 필요할 수 있다. 지나치게 제한적인 수용 영역은 신경망이 의미 있는 패턴(Meaningful Patterns)을 주변 시각적 구조(Surrounding Visual Structures)와 구분하는 것을 방해할 수 있다.

로봇 인지 시스템(Robotic Perception Systems) 역시 운용 환경(Operational Environments)에 적합한 수용 영역을 필요로 한다. 항법(Navigation), 장애물 검출(Obstacle Detection), 장면 이해(Scene Understanding)는 지역적 시각 증거(Localized Visual Evidence)와 더욱 광범위한 환경적 문맥(Environmental Context)에 동시에 의존하는 경우가 많다. 그러나 더 깊은 신경망(Deeper Networks) 또는 더 큰 커널을 통해 수용 영역의 포괄 범위를 증가시키면 추가적인 지연 시간(Additional Latency)이 발생할 수 있으므로, 실시간 엣지 추론(Real-Time Edge Inference)에서는 아키텍처 효율성(Architectural Efficiency)이 특히 중요하다.

수용 영역 계산에서는 공간적 포괄 범위(Spatial Coverage)와 특징 맵 해상도(Feature Map Resolution)도 구분해야 한다. 신경망은 반복적인 다운샘플링(Repeated Downsampling)을 통해 저해상도 특징 맵(Low-Resolution Feature Maps)을 생성하면서도 넓은 수용 영역을 확보할 수 있다. 반대로 팽창 합성곱은 더 높은 특징 맵 해상도를 유지하면서 공간적 포괄 범위를 확장할 수 있다. 이러한 대안은 위치 추정 정확도(Localization Accuracy), 메모리 사용량(Memory Consumption), 연산 복잡도(Computational Complexity), 문맥적 이해(Contextual Understanding) 사이에서 서로 다른 상충 관계(Trade-Offs)를 형성한다.

실용적인 수용 영역 분석(Practical Receptive Field Analysis)은 신경망 전체에 걸쳐 커널 차원(Kernel Dimensions), 스트라이드 값(Stride Values), 팽창률(Dilation Rates), 유효 스트라이드(Effective Strides)를 추적함으로써 구현할 수 있다. 직사각형 커널(Rectangular Kernels) 또는 비대칭 구성(Asymmetric Configurations)을 사용하는 경우 높이(Height)와 너비(Width)는 독립적으로 계산되어야 한다. 이후 아키텍처 기반 계산(Architectural Calculations)을 기울기 기반 측정(Gradient-Based Measurements)으로 보완하여 학습된 모델(Trained Models)이 사용 가능한 공간적 포괄 범위를 효과적으로 활용하는지를 분석할 수 있다.

궁극적으로 수용 영역(Receptive Field)은 지역적 합성곱 연산(Localized Convolutional Operations)과 계층적 시각 이해(Hierarchical Visual Understanding) 사이의 관계를 확립한다. 수용 영역의 확장은 CNN이 인접한 픽셀 사이의 관계(Neighboring Pixel Relationships)를 점차 더욱 포괄적인 특징 표현(Comprehensive Feature Representations)으로 변환할 수 있도록 한다. 이론적 포괄 범위(Theoretical Coverage), 유효 영향력(Effective Influence), 공간적 정렬(Spatial Alignment), 아키텍처의 상충 관계(Architectural Trade-Offs)를 이해하는 것은 특징 맵(Feature Maps), 채널 표현(Channel Representations), 고급 CNN 아키텍처(Advanced CNN Architectures)를 분석하기 위한 필수적인 기반을 제공한다.

## 01.07 Feature Maps and Channels

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

특징 맵(Feature Maps)과 채널(Channels)은 입력 이미지(Input Images)와 중간 텐서(Intermediate Tensors)에서 추출된 정보를 표현하는 합성곱 신경망(Convolutional Neural Networks, CNNs)의 기본적인 구성 요소이다. 특징 맵은 특정 학습된 변환(Learned Transformation)에 의해 생성된 응답의 공간적 분포(Spatial Distribution)를 설명하는 반면, 채널은 텐서 내부에서 여러 특징 맵을 구성한다. 이러한 두 가지 요소는 CNN이 시각적 정보(Visual Information)에 대한 계층적 표현(Hierarchical Representations)을 구축할 수 있도록 한다.

입력 이미지(Input Image)는 일반적으로 공간적 차원(Spatial Dimensions)과 채널 차원(Channel Dimension)을 포함하는 다차원 텐서(Multidimensional Tensor)로 표현된다. 회색조 이미지(Grayscale Image)는 픽셀 밝기(Pixel Intensity)를 나타내는 하나의 채널을 포함하는 반면, RGB 이미지는 빨간색(Red), 녹색(Green), 파란색(Blue) 구성 요소에 대응하는 세 개의 채널을 포함한다. 이러한 원본 입력 채널(Original Input Channels)은 신경망 학습(Neural Network Training)을 통해 학습된 특징이 아니라 직접 관측된 시각적 정보(Directly Observed Visual Information)를 설명한다.

합성곱 계층(Convolutional Layer)이 입력 텐서를 처리할 때 각각의 합성곱 필터(Convolutional Filter)는 출력 활성화 값(Output Activations)의 공간적 배열(Spatial Arrangement)을 생성한다. 이러한 배열은 일반적으로 특징 맵(Feature Map) 또는 활성화 맵(Activation Map)이라고 불린다. 각각의 활성화 값은 특정 입력 영역(Input Region)에 대한 해당 필터의 응답(Response)을 나타낸다. 따라서 전체 특징 맵은 학습된 변환이 공간적 위치(Spatial Locations) 전체에서 어디에 얼마나 강하게 반응하는지를 설명한다.

합성곱 계층은 일반적으로 독립적으로 학습 가능한 여러 필터(Independently Trainable Filters)를 포함하므로 동일한 입력 텐서에서 서로 다른 특성(Different Characteristics)을 추출할 수 있다. 표준 합성곱(Standard Convolution)에서 각각의 필터는 하나의 출력 특징 맵(Output Feature Map)을 생성한다. 이러한 특징 맵은 채널 차원을 따라 쌓여 다차원 출력 텐서(Multidimensional Output Tensor)를 구성한다. 따라서 합성곱 필터의 수(Number of Convolutional Filters)는 출력 채널의 수(Number of Output Channels)를 결정한다.

예를 들어, 224 × 224의 공간적 차원을 가진 RGB 입력 이미지가 64개의 필터를 포함하는 합성곱 계층에 의해 처리되는 경우를 고려할 수 있다. 각각의 필터가 스트라이드(Stride) 1과 적절한 패딩(Padding)을 적용한 3 × 3 커널(Kernel)을 사용하는 경우, 결과적인 출력 텐서는 채널 우선 규약(Channels-First Convention)에 따라 64 × 224 × 224의 차원을 가진다. 64개의 채널 각각은 원본 이미지(Original Image)에 대한 서로 다른 학습된 변환을 나타낸다.

특징 맵(Feature Map)과 채널(Channel)이라는 용어는 중간 CNN 표현(Intermediate CNN Representations)을 설명할 때 서로 교환 가능한 의미로 자주 사용된다. 그러나 더욱 정확하게 말하면 채널은 텐서의 특정 차원 또는 구성 요소(Component)를 의미하는 반면, 특징 맵은 해당 구성 요소와 관련된 공간적 활성화 값(Spatial Activation Values)을 의미한다. 이러한 구분은 텐서 구조(Tensor Structures), 합성곱 연산(Convolutional Operations), 학습된 특징 사이의 관계(Relationships Between Learned Features)를 분석할 때 유용하다.

원본 RGB 채널(Original RGB Channels)과 달리 중간 특징 채널(Intermediate Feature Channels)은 반드시 직접적으로 해석할 수 있는 물리량(Interpretable Physical Quantities)에 대응하지는 않는다. 이러한 채널의 수치 값(Numerical Values)은 학습된 합성곱 가중치(Learned Convolutional Weights), 활성화 함수(Activation Functions), 선행 신경망 연산(Preceding Network Operations)에 의해 결정된다. 일부 채널은 에지(Edges) 또는 텍스처(Textures)에 강하게 반응할 수 있는 반면, 다른 채널은 단순한 인간의 개념(Human Concepts)으로 설명하기 어려운 시각적 특성의 조합(Combinations of Visual Characteristics)을 인코딩할 수 있다.

초기 합성곱 계층(Early Convolutional Layers)은 상대적으로 단순한 시각적 구조(Simple Visual Structures)와 관련된 특징 맵을 생성하는 경우가 많다. 이러한 구조에는 수평 에지(Horizontal Edges), 수직 경계(Vertical Boundaries), 색상 전이(Color Transitions), 모서리(Corners), 반복적인 텍스처(Repetitive Textures)가 포함될 수 있다. 초기 계층은 상대적으로 작은 수용 영역(Receptive Fields)을 가지므로 활성화 값은 완전한 객체(Complete Objects) 또는 광범위한 의미적 문맥(Semantic Contexts)보다는 인접한 입력 픽셀 사이의 지역적 관계(Localized Relationships)를 주로 반영한다.

중간 합성곱 계층(Intermediate Convolutional Layers)은 더욱 복잡한 표현(Complex Representations)을 구성하기 위해 여러 선행 특징 채널(Preceding Feature Channels)의 정보를 결합한다. 필터는 에지 응답(Edge Responses), 텍스처 패턴(Texture Patterns), 기하학적 관계(Geometric Relationships)를 통합하여 객체 구성 요소(Object Components)와 관련된 활성화 값을 생성할 수 있다. 이러한 과정은 특징 추출(Feature Extraction)이 독립적인 공간적 필터링(Independent Spatial Filtering)에만 국한되지 않고 채널 차원 전체에 걸친 학습 기반 통합(Learned Integration)도 포함한다는 것을 보여준다.

심층 합성곱 계층(Deeper Convolutional Layers)은 일반적으로 점차 추상적이고 작업 특화된 정보(Abstract and Task-Specific Information)를 포함하는 특징 맵을 생성한다. 더 넓은 수용 영역은 개별 활성화 값(Individual Activations)이 더욱 광범위한 입력 영역(Broader Input Regions)에서 획득한 증거를 통합할 수 있도록 한다. 학습 목표(Training Objective)에 따라 이러한 표현은 객체 범주(Object Categories), 구조적 배치(Structural Arrangements), 환경적 특성(Environmental Characteristics), 또는 목표 응용 분야(Target Application)와 관련된 기타 의미적 속성(Semantic Properties)에 민감하게 반응할 수 있다.

특징 맵의 계층적 변환(Hierarchical Transformation)은 CNN 아키텍처(CNN Architectures)를 정의하는 핵심적인 특성 중 하나이다. 신경망은 단일 특징 추출 연산(Single Feature Extraction Operation)을 통해 이미지를 처리하는 대신 원시 픽셀 정보(Raw Pixel Information)를 점차 더욱 유용한 정보 표현(Informative Representations)으로 변환한다. 각각의 계층은 선행 계층(Preceding Layers)의 출력을 기반으로 구성되며, 반복적인 합성곱 변환(Convolutional Transformations)과 비선형 변환(Nonlinear Transformations)을 통해 복잡한 시각적 패턴(Complex Visual Patterns)이 형성될 수 있도록 한다.

표준 합성곱은 각각의 출력 특징 맵을 생성할 때 모든 입력 채널(Input Channels)의 정보를 통합한다. 32개의 채널을 포함하는 입력 텐서에 대해 연산을 수행하는 필터는 각각의 입력 채널에 대응하는 공간적 가중치 행렬(Spatial Weight Matrix)을 포함해야 한다. 이러한 개별 채널에서 생성된 응답은 누적(Accumulation)되며, 선택적인 편향(Optional Bias)이 추가되어 각각의 공간적 위치에서 출력 활성화 값(Output Activation)을 생성한다.

예를 들어, 32개의 입력 채널을 전달받고 3 × 3 크기의 필터 64개를 포함하는 합성곱 계층은 18,432개의 학습 가능한 가중치(Trainable Weights)를 필요로 한다. 각각의 출력 채널은 자체적인 학습된 가중치 집합(Collection of Learned Weights)을 통해 전체 32개 입력 채널의 정보를 결합함으로써 생성된다. 이러한 구성은 신경망이 새로운 공간적 패턴(Spatial Patterns)을 식별하는 동시에 이전에 추출된 특징(Previously Extracted Features) 사이의 관계를 발견할 수 있도록 한다.

특징 맵 차원(Feature Map Dimensions)은 커널 크기(Kernel Size), 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation)과 같은 합성곱 매개변수(Convolutional Parameters)에 의해 결정된다. 출력 채널의 수는 필터의 수에 의해 독립적으로 결정된다. 따라서 CNN 설계자는 공간 해상도(Spatial Resolution)와 채널 용량(Channel Capacity)을 개별적으로 제어할 수 있으며, 이를 통해 서로 다른 처리 단계(Processing Stages)에서 세밀한 공간적 정보(Detailed Spatial Information) 또는 더욱 다양한 학습된 특징 표현(Learned Feature Representations)을 강조할 수 있다.

많은 CNN 아키텍처는 특징 채널의 수를 증가시키면서 공간적 차원을 점진적으로 감소시킨다. 예를 들어, 112 × 112 해상도에서 64개의 채널을 포함하는 초기 표현(Initial Representation)은 56 × 56 해상도에서 128개의 채널을 포함하는 표현으로 변환될 수 있다. 이러한 아키텍처 패턴(Architectural Pattern)은 공간적 처리 요구사항(Spatial Processing Requirements)을 감소시키면서 점차 복잡해지는 시각적 특성을 표현하기 위한 추가적인 채널(Additional Channels)을 제공한다.

채널 수(Number of Channels)를 증가시키면 더욱 많은 독립적인 학습된 변환(Independently Learned Transformations)을 허용함으로써 합성곱 계층의 표현 용량(Representational Capacity)을 향상시킬 수 있다. 그러나 추가적인 채널은 매개변수 요구사항(Parameter Requirements), 활성화 메모리 사용량(Activation Memory Consumption), 연산 복잡도(Computational Complexity)도 증가시킨다. 과도한 채널 확장(Excessive Channel Expansion)은 중복된 표현(Redundant Representations)을 생성하거나 과적합 위험(Overfitting Risks)을 증가시킬 수 있으며, 특히 사용 가능한 학습 데이터(Available Training Data)가 제한적인 경우 이러한 문제가 더욱 중요해진다.

풀링(Pooling) 또는 스트라이드 합성곱(Strided Convolution)을 통해 공간 해상도를 감소시키면 특징 텐서(Feature Tensors) 내부에 저장되는 활성화 값의 수를 상당히 감소시킬 수 있다. 그럼에도 불구하고 이러한 감소는 중요한 공간적 세부 정보(Spatial Details)를 제거할 수 있다. 따라서 공간 해상도와 채널 용량 사이의 균형(Balance Between Spatial Resolution and Channel Capacity)은 핵심적인 아키텍처 고려사항(Architectural Consideration)이며, 특히 작은 객체(Small Objects), 정밀한 위치 추정(Precise Localization), 자원이 제한된 추론 환경(Resource-Constrained Inference Environments)을 포함하는 응용 분야에서 중요하다.

특징 맵은 일반적으로 합성곱 이후 비선형 활성화 함수(Nonlinear Activation Functions)를 통해 처리된다. 예를 들어, 정류 선형 유닛(Rectified Linear Unit, ReLU)은 양의 활성화 값(Positive Activations)을 보존하면서 음의 활성화 값(Negative Activations)을 0으로 대체한다. 이러한 변환은 특징 응답의 분포(Distribution of Feature Responses)를 변경하며, 연속적인 합성곱 계층이 선형 연산(Linear Operations)만으로는 충분히 표현할 수 없는 비선형 관계(Nonlinear Relationships)를 학습할 수 있도록 한다.

정규화 기법(Normalization Techniques) 역시 특징 맵의 수치적 특성(Numerical Characteristics)에 영향을 미친다. 예를 들어, 배치 정규화(Batch Normalization)는 학습 과정에서 채널별 통계량(Channel-Specific Statistics)을 사용하여 활성화 값을 정규화하고, 학습 가능한 스케일링 매개변수(Learnable Scaling Parameters)와 이동 매개변수(Shifting Parameters)를 적용한다. 이러한 연산은 최적화 안정성(Optimization Stability)을 향상시키고 활성화 분포(Activation Distributions)를 조절할 수 있다. 따라서 정규화는 연속적인 합성곱 처리 단계(Convolutional Processing Stages) 사이에서 정보가 전달되는 방식에 영향을 미친다.

특징 맵은 합성곱 가중치와 후속 연산(Subsequent Operations)에 따라 양수, 음수 또는 0의 활성화 값(Positive, Negative, or Zero-Valued Activations)을 포함할 수 있다. 큰 양의 활성화 값(Large Positive Activation)은 학습된 패턴(Learned Pattern)에 대한 강한 응답(Strong Response)을 나타낼 수 있는 반면, 음의 활성화 값은 비선형 처리(Nonlinear Processing) 이전에 반대 방향의 응답(Opposing Response)을 나타낼 수 있다. 그러나 활성화 크기(Activation Magnitude)만으로는 특정 특징의 의미적 중요성(Semantic Importance)을 반드시 확립할 수 있는 것은 아니다.

채널별 분석(Channel-Wise Analysis)은 CNN의 내부 동작(Internal Behavior)을 조사하기 위한 유용한 접근법을 제공한다. 개별 특징 맵(Individual Feature Maps)을 분석하여 어떤 공간적 영역이 강한 응답을 생성하고 이러한 응답이 서로 다른 입력(Different Inputs)에 따라 어떻게 변화하는지를 확인할 수 있다. 이러한 분석은 특정 채널이 의미 있는 시각적 구조(Meaningful Visual Structures), 관련성이 없는 배경 패턴(Irrelevant Background Patterns), 또는 학습 데이터 내부의 잠재적으로 바람직하지 않은 상관관계(Undesirable Correlations)에 민감하게 반응하는지를 밝혀낼 수 있다.

특징 맵 시각화(Feature Map Visualization)는 일반적으로 활성화 값을 회색조 이미지(Grayscale Images) 또는 색상으로 구분된 공간적 표현(Color-Coded Spatial Representations)으로 변환하는 과정을 포함한다. 서로 다른 채널은 상당히 다른 수치 범위(Numerical Ranges)를 포함할 수 있으므로 시각화 이전에 정규화(Normalization)가 자주 적용된다. 그러나 각각의 특징 맵을 독립적으로 정규화하면 절대적인 활성화 크기(Absolute Activation Magnitude)의 차이가 가려질 수 있으므로 채널 사이의 응답을 비교할 때 신중한 해석(Careful Interpretation)이 필요하다.

특징 맵과 수용 영역 사이의 관계(Relationship Between Feature Maps and Receptive Fields)는 공간적 표현(Spatial Representations)을 이해하는 데 특히 중요하다. 각각의 활성화 값은 원본 입력(Original Input) 내부의 특정 수용 영역에 대응한다. 초기 특징 맵(Early Feature Maps)은 상대적으로 지역적인 이미지 영역(Localized Image Regions)을 설명하는 반면, 심층 특징 맵(Deeper Feature Maps)은 더욱 넓은 공간적 영역(Larger Spatial Areas)에 걸쳐 정보를 통합한다. 따라서 서로 다른 계층에서 동일한 공간적 좌표(Spatial Coordinate)는 상당히 다른 입력 영역을 나타낼 수 있다.

특징 채널은 특화된 응답(Specialized Responses)을 형성할 수 있지만, 의미 있는 시각적 개념(Meaningful Visual Concepts)은 여러 채널을 포함하는 분산된 활성화 패턴(Distributed Activation Patterns)을 통해 표현되는 경우가 많다. 단일 채널(Single Channel)이 반드시 단일 객체(Single Object) 또는 의미적 범주(Semantic Category)에 대응하는 것은 아니다. 대신 복잡한 표현은 신경망 전체에 걸쳐 수많은 채널과 공간적 위치에 분산된 활성화 값의 조합(Combinations of Activations)으로부터 형성될 수 있다.

1 × 1 합성곱(1 × 1 Convolution)은 인접한 공간적 위치(Neighboring Spatial Positions)를 직접적으로 결합하지 않고 채널 표현(Channel Representations)을 변환하기 위한 효율적인 메커니즘(Efficient Mechanism)을 제공한다. 각각의 위치에서 이러한 연산은 사용 가능한 입력 채널의 학습된 조합(Learned Combinations)을 계산한다. 이러한 기법은 후속 공간적 합성곱 연산(Spatial Convolutional Operations) 이전에 채널 차원을 감소시키거나, 표현 용량을 확장하거나, 특징 정보(Feature Information)를 재구성할 수 있다.

병목 아키텍처(Bottleneck Architectures)는 연산 비용이 높은 공간적 커널(Computationally Expensive Spatial Kernels)을 적용하기 전에 채널 수를 감소시키기 위해 1 × 1 합성곱을 자주 활용한다. 공간적 특징 추출(Spatial Feature Extraction) 이후에는 또 다른 1 × 1 합성곱이 채널 차원을 복원(Restore)하거나 확장(Expand)할 수 있다. 이러한 구성은 복잡한 특징 표현을 구축할 수 있는 능력을 보존하면서 연산 요구사항(Computational Requirements)을 감소시키며, 잔차 신경망 아키텍처(Residual Network Architectures)에서 널리 사용된다.

그룹 합성곱(Grouped Convolution)은 입력 채널과 출력 채널을 별도의 그룹(Separate Groups)으로 분할함으로써 기존의 채널 통합(Channel Integration) 방식을 변경한다. 각각의 그룹은 전체 입력 텐서(Complete Input Tensor)에 접근하는 대신 이에 대응하는 입력 채널의 부분집합(Subset of Input Channels)만을 처리한다. 이러한 구성은 매개변수 요구사항과 산술 연산(Arithmetic Operations)을 감소시키지만, 서로 다른 채널 그룹(Channel Groups) 사이의 정보 교환(Information Exchange)을 촉진하기 위해 추가적인 메커니즘(Additional Mechanisms)이 필요할 수 있다.

깊이별 합성곱(Depthwise Convolution)은 더욱 특화된 형태의 채널별 공간 처리(Channel-Wise Spatial Processing)를 나타낸다. 각각의 입력 채널은 자체적인 공간적 필터(Spatial Filter) 또는 필터 집합(Set of Filters)에 의해 독립적으로 처리된다. 깊이별 분리 합성곱(Depthwise Separable Convolution)은 이후 점별 합성곱(Pointwise Convolution)을 적용하여 채널 전체에 걸쳐 정보를 통합한다. 공간적 특징 추출과 채널 통합을 분리하면 경량 CNN 아키텍처(Lightweight CNN Architectures)의 연산 효율성(Computational Efficiency)을 상당히 향상시킬 수 있다.

채널 어텐션 메커니즘(Channel Attention Mechanisms)은 특정 입력에 대한 특징 채널의 관련성(Relevance)에 따라 적응형 가중치 부여(Adaptive Weighting)를 도입한다. 예를 들어, 압축 및 활성화 신경망(Squeeze-and-Excitation Networks, SE Networks)은 공간적 정보를 집계하고 채널별 스케일링 계수(Channel-Specific Scaling Coefficients)를 생성한다. 이러한 계수는 유용한 정보를 포함하는 특징 채널(Informative Feature Channels)을 강조하고 상대적으로 유용성이 낮은 응답(Less Useful Responses)을 억제함으로써 신경망이 내부 표현(Internal Representations)을 동적으로 조정할 수 있도록 한다.

서로 다른 신경망 깊이(Network Depths)에서 생성된 특징 맵은 다중 스케일 특징 통합(Multiscale Feature Integration)을 통해 결합할 수도 있다. 특징 피라미드 아키텍처(Feature Pyramid Architectures)는 초기 계층의 고해상도 표현(High-Resolution Representations)과 심층 계층의 더욱 풍부한 의미적 표현(Semantically Richer Representations)을 통합한다. 이러한 접근법은 정확한 공간적 위치 추정(Accurate Spatial Localization)과 추상적인 의미적 이해(Abstract Semantic Understanding)가 모두 필요한 객체 검출(Object Detection)과 분할(Segmentation)에서 특히 유용하다.

건너뛰기 연결(Skip Connections)은 서로 다른 처리 단계 전체에 걸쳐 특징 맵을 결합하기 위한 또 다른 메커니즘을 제공한다. 잔차 연결(Residual Connections)은 일반적으로 요소별 덧셈(Element-Wise Addition)을 통해 호환 가능한 텐서(Compatible Tensors)를 결합하는 반면, 특정 인코더-디코더 아키텍처(Encoder-Decoder Architectures)는 채널 차원을 따라 특징 맵을 연결(Concatenation)한다. 덧셈(Addition)은 기존 채널 수(Existing Channel Count)를 보존하는 반면, 연결은 일반적으로 후속 계층에서 사용할 수 있는 채널 수를 증가시킨다.

전역 풀링(Global Pooling)은 공간적 특징 맵(Spatial Feature Maps)을 압축된 채널 수준 표현(Compact Channel-Level Representations)으로 변환한다. 전역 평균 풀링(Global Average Pooling, GAP)은 각각의 채널 내부에 존재하는 모든 공간적 위치의 평균 활성화 값(Mean Activation)을 계산하는 반면, 전역 최대 풀링(Global Max Pooling, GMP)은 가장 강한 응답(Strongest Response)을 유지한다. 이러한 연산은 명시적인 공간적 차원(Explicit Spatial Dimensions)을 제거하고 정밀한 공간적 위치 추정이 필요하지 않은 분류(Classification), 회귀(Regression), 기타 예측 작업(Prediction Tasks)을 위한 효율적인 특징 벡터(Feature Vectors)를 제공한다.

특징 맵 저장(Feature Map Storage)은 특히 학습 과정에서 CNN 메모리 사용량(CNN Memory Consumption)의 상당한 부분을 차지한다. 중간 활성화 값(Intermediate Activations)은 역전파(Backpropagation) 과정에서 기울기 계산(Gradient Calculations)을 지원하기 위해 자주 유지된다. 따라서 큰 공간적 차원(Large Spatial Dimensions), 높은 채널 수(High Channel Counts), 상당한 배치 크기(Large Batch Sizes)는 전체 학습 가능한 모델 매개변수(Trainable Model Parameters)의 수가 상대적으로 적은 경우에도 상당한 메모리 요구사항(Memory Requirements)을 발생시킬 수 있다.

텐서 레이아웃(Tensor Layout)은 특징 맵 처리(Feature Map Processing)의 구현 및 연산 효율성에도 영향을 미친다. PyTorch는 일반적으로 N × C × H × W 규약을 사용하는 반면, TensorFlow는 N × H × W × C 규약을 자주 사용한다. 두 규약은 개념적으로 동일한 정보(Equivalent Conceptual Information)를 표현하지만, 메모리 구성(Memory Organization)은 서로 다르다. 합성곱, 정규화, 풀링, 텐서 변환 연산(Tensor Transformation Operations)을 구현할 때 채널 차원을 정확하게 식별하는 것은 필수적이다.

산업용 컴퓨터 비전(Industrial Computer Vision)과 로봇 인지(Robotic Perception)에서 특징 맵 구성(Feature Map Configurations)은 작업 요구사항(Task Requirements)과 배포 제약조건(Deployment Constraints)을 모두 반영해야 한다. 작은 결함(Small Defects)을 검출하려면 고해상도 표현이 필요할 수 있는 반면, 장면 이해(Scene Understanding)는 더욱 심층적인 의미적 채널(Deeper Semantic Channels)로부터 이점을 얻을 수 있다. 자원이 제한된 엣지 장치(Resource-Constrained Edge Devices)는 허용 가능한 추론 지연 시간(Inference Latency)과 운용 효율성(Operational Efficiency)을 달성하기 위해 채널 수와 활성화 메모리(Activation Memory)를 신중하게 제어해야 한다.

궁극적으로 특징 맵(Feature Maps)과 채널(Channels)은 CNN 아키텍처의 표현 기반(Representational Foundation)을 확립한다. 특징 맵은 학습된 응답(Learned Responses)의 공간적 구성(Spatial Organization)을 보존하는 반면, 채널은 시각적 정보에 대한 여러 상호 보완적인 변환(Complementary Transformations)을 제공한다. 이러한 요소의 차원(Dimensions), 계층적 발전(Hierarchical Development), 채널 통합(Channel Integration), 연산 요구사항(Computational Requirements)을 이해하는 것은 고전적 CNN 아키텍처(Classical CNN Architectures), 현대적 백본(Modern Backbones), 고급 컴퓨터 비전 시스템(Advanced Computer Vision Systems)을 학습하는 데 필수적이다.
