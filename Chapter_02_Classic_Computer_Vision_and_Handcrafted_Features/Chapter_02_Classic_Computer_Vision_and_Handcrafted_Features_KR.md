**Volume 20. Convolutional Neural Networks**

# 02. Classic Computer Vision and Handcrafted Features

## 02.00 Why Classical Computer Vision Matters

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

고전적 컴퓨터 비전(Classical Computer Vision)은 현대 시각 지능(Visual Intelligence)이 발전하는 데 기반이 된 수학적·계산적 토대를 의미한다. 딥러닝(Deep Learning)이 이미지 인식(Image Recognition)의 지배적인 접근 방식으로 자리 잡기 이전에 연구자들은 시각 데이터(Visual Data)로부터 의미 있는 정보를 명시적으로 추출하는 알고리즘을 설계하였다. 이러한 방법은 원시 픽셀 값(Raw Pixel Values)을 색상(Color), 경계(Edge), 형태(Shape), 질감(Texture), 공간적 관계(Spatial Relationship), 주파수 특성(Frequency Characteristics)을 설명하는 구조화된 표현(Structured Representation)으로 변환하였다.

고전적 컴퓨터 비전을 이해하는 것은 합성곱 신경망(Convolutional Neural Network, CNN)이 시각 정보 처리(Visual Information Processing)의 기본 원리를 제거하지 않기 때문에 중요하다. 오히려 CNN은 계층적 표현 학습(Hierarchical Representation Learning)과 데이터 기반 최적화(Data-driven Optimization)를 통해 이러한 원리를 확장한다. 합성곱 계층(Convolutional Layer)에서 수행되는 많은 연산은 공간 필터링(Spatial Filtering), 기울기 추출(Gradient Extraction), 지역 특징 검출(Local Feature Detection), 다중 스케일 분석(Multi-scale Analysis)과 같은 전통적인 이미지 처리 기법과 유사하다.

컴퓨터 비전(Computer Vision)의 근본적인 목적은 시각적 관측(Visual Observation)을 인식(Recognition), 측정(Measurement), 해석(Interpretation), 의사결정(Decision-making)을 지원하는 의미 있는 표현으로 변환하는 것이다. 원시 이미지(Raw Image)는 방대한 수치 정보를 포함하지만, 개별 픽셀 값만으로는 충분한 의미적 이해(Semantic Understanding)를 제공하기 어렵다. 고전적 컴퓨터 비전은 불필요한 정보를 억제하면서 관련 시각 구조(Visual Structure)를 강조하는 수학적으로 정의된 변환(Mathematically Defined Transformation)을 적용하여 이러한 문제를 해결한다.

딥러닝이 광범위하게 도입되기 이전의 컴퓨터 비전 시스템(Computer Vision System)은 일반적으로 독립적으로 설계된 여러 처리 단계(Processing Stage)로 구성되었다. 이미지는 획득(Image Acquisition), 정규화(Normalization), 필터링(Filtering) 과정을 거쳐 수작업 설계 특징 표현(Handcrafted Feature Representation)으로 변환되었다. 이러한 표현은 이후 통계적 방법(Statistical Method), 기하학적 알고리즘(Geometric Algorithm), 머신러닝 분류기(Machine Learning Classifier)를 통해 처리되었다. 전체 시스템의 효과는 특징 공학(Feature Engineering)의 품질에 크게 의존하였다.

수작업 설계 특징(Handcrafted Feature)은 수학적 원리(Mathematical Principle), 도메인 지식(Domain Knowledge), 물리적 환경(Physical Environment)에 대한 가정을 기반으로 명시적으로 설계된 시각 표현이다. 신경망 학습 과정에서 최적화를 통해 형성되는 학습된 특징(Learned Feature)과 달리, 수작업 설계 특징은 사전에 정의된 계산 구조(Computational Structure)를 가진다. 이러한 특징의 응답(Response)은 밝기 변화(Brightness Variation), 방향성 기울기(Directional Gradient), 질감 패턴(Texture Pattern), 공간 주파수 분포(Spatial Frequency Distribution) 등의 관점에서 직접적으로 해석할 수 있는 경우가 많다.

고전적 컴퓨터 비전의 중요한 공헌 중 하나는 시각 정보가 상호 보완적인 여러 채널(Complementary Channels)을 통해 표현될 수 있다는 사실을 인식한 것이다. 일반적인 디지털 이미지(Digital Image)는 적색(Red), 녹색(Green), 청색(Blue) 채널을 포함하지만, 이러한 채널은 시각 정보를 구성하는 여러 가능한 방식 중 하나에 불과하다. 색상 변환(Color Transformation), 미분 연산(Derivative Operation), 통계적 필터링(Statistical Filtering), 주파수 영역 분해(Frequency-domain Decomposition)를 통해 추가적인 표현을 생성할 수 있다.

색상 공간 변환(Color Space Transformation)은 수학적 표현(Mathematical Representation)이 시각 분석(Visual Analysis)에 어떠한 영향을 미치는지를 보여준다. RGB는 가산 색상 성분(Additive Color Component)을 통해 이미지를 표현하며, HSV는 색상(Hue), 채도(Saturation), 명도(Value) 관련 정보를 분리한다. LAB는 인간이 지각하는 색상 차이(Perceptual Color Difference)를 근사하도록 설계된 표현을 제공하는 반면, YCbCr은 휘도(Luminance)와 색차(Chrominance)를 분리한다. 각각의 표현은 서로 다른 시각적 특성을 강조하며 다양한 공학적 목적(Engineering Objective)을 지원한다.

다중 색상 공간 표현(Multi-color-space Representation)은 여러 변환된 이미지 채널에서 상호 보완적인 정보를 결합함으로써 이러한 개념을 확장한다. 예를 들어 산업 검사 시스템(Industrial Inspection System)은 전반적인 외관(General Appearance)을 분석하기 위해 RGB를 사용하고, 색상 분할(Color Segmentation)을 위해 HSV를 사용하며, 미세한 색상 차이(Subtle Color Difference)를 분석하기 위해 LAB를 사용할 수 있다. 이러한 채널 확장(Channel Expansion)은 새로운 센서 측정값(Sensor Measurement)을 생성하지는 않지만, 기존 정보를 후속 특징 추출(Feature Extraction)과 의사결정에 유리한 형태로 표현할 수 있다.

경계 검출(Edge Detection)은 고전적 컴퓨터 비전과 합성곱 신경망 사이의 또 다른 근본적인 연결 관계를 제공한다. 경계는 이미지 강도(Image Intensity)의 중요한 공간적 변화를 나타내며, 일반적으로 객체 경계(Object Boundary), 표면 전이(Surface Transition), 구조적 불연속성(Structural Discontinuity)에 대응한다. 소벨(Sobel), 샤르(Scharr), 라플라시안(Laplacian) 필터와 같은 고전적 연산자(Classical Operator)는 수학적으로 정의된 미분 근사(Derivative Approximation)를 통해 이러한 변화를 추출한다.

캐니 경계 검출기(Canny Edge Detector)는 여러 단순한 연산을 구조화된 시각 처리 파이프라인(Visual Processing Pipeline)으로 결합하는 방법을 보여준다. 가우시안 평활화(Gaussian Smoothing)는 잡음(Noise)을 감소시키고, 기울기 계산(Gradient Computation)은 강도 전이(Intensity Transition)를 식별한다. 비최대 억제(Non-maximum Suppression)는 경계 위치의 정확성(Edge Localization)을 향상시키며, 히스테리시스 임계값 처리(Hysteresis Thresholding)는 의미 있는 경계 응답을 연결한다. 이러한 순차적 구성(Sequential Organization)은 신뢰할 수 있는 시각 표현을 생성하기 위해 상호 보완적인 연산을 결합하는 것이 중요함을 보여준다.

기울기 크기(Gradient Magnitude)와 기울기 방향(Gradient Orientation)은 이진 경계 맵(Binary Edge Map)만을 사용하는 것보다 풍부한 정보를 제공한다. 기울기 크기는 지역적 강도 변화(Local Intensity Variation)의 정도를 나타내며, 기울기 방향은 변화가 발생하는 방향을 식별한다. 이러한 수치는 객체 윤곽(Object Contour), 방향성 구조(Directional Structure), 지역적 기하학 패턴(Local Geometric Pattern)을 표현하는 데 활용된다. 이와 유사한 방향성 응답(Directional Response)은 학습된 신경망의 초기 합성곱 계층(Early Convolutional Layer)에서도 빈번하게 관찰된다.

방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG)은 지역적 기울기 정보를 구조화된 특징 기술자(Feature Descriptor)로 구성하는 방법을 보여준다. 공간 영역(Spatial Region) 내에서 기울기 방향을 누적하고 지역 정규화(Local Normalization)를 적용함으로써 HOG는 특정 조명 변화(Illumination Variation)에 대한 민감도를 감소시키면서 객체의 특징적인 형태를 포착한다. 이러한 방법은 전통적인 보행자 검출(Pedestrian Detection)과 객체 인식(Object Recognition) 시스템에서 특히 중요한 역할을 수행하였다.

하르 유사 특징(Haar-like Feature)과 에이다부스트(AdaBoost)는 고전적 컴퓨터 비전의 발전 과정에서 또 다른 중요한 단계를 나타낸다. 하르 유사 특징은 인접한 직사각형 영역(Rectangular Region) 사이의 강도 차이(Intensity Difference)를 표현하며, 에이다부스트는 유용한 약한 분류기(Weak Classifier)를 선택하고 결합한다. 이러한 방법의 통합은 특히 얼굴 검출(Face Detection) 분야에서 효율적인 객체 검출 시스템을 구현할 수 있도록 하였으며, 수작업 설계 특징 추출과 데이터 기반 분류기 학습(Data-driven Classifier Learning)이 결합될 수 있음을 보여주었다.

질감 분석(Texture Analysis)은 객체 경계와 색상 분포(Color Distribution)를 넘어 시각 표현의 범위를 확장한다. 많은 재료(Material)와 표면(Surface)은 반복 패턴(Repeated Pattern), 지역적 강도 관계(Local Intensity Relationship), 거칠기(Roughness), 방향성 구조를 통해 구분된다. 고전적 질감 기술자(Classical Texture Descriptor)는 이러한 특성에 대한 정량적 측정값(Quantitative Measurement)을 제공하므로 산업 검사(Industrial Inspection), 의료 영상(Medical Imaging), 재료 분류(Material Classification), 환경 인식(Environmental Perception)에서 중요한 가치를 가진다.

지역 이진 패턴(Local Binary Pattern, LBP)은 중심 픽셀(Central Pixel)과 주변 픽셀(Neighboring Pixel)의 강도를 비교하여 질감을 표현한다. 이러한 비교를 통해 생성된 이진 패턴(Binary Pattern)은 지역적 공간 배열(Local Spatial Arrangement)을 설명하며, 히스토그램(Histogram) 형태로 집계될 수 있다. LBP는 비교적 단순한 수학적 비교 연산(Mathematical Comparison Operation)을 통해 판별력 있는 표현(Discriminative Representation)을 생성하면서 특정 단조 조명 변환(Monotonic Illumination Transformation)에 대한 강건성을 제공할 수 있음을 보여준다.

하라릭 질감 특징(Haralick Texture Feature)은 회색조 동시 발생 행렬(Gray-level Co-occurrence Matrix, GLCM)을 기반으로 하는 통계적 접근 방식(Statistical Approach)을 제공한다. 이러한 행렬은 지정된 공간적 거리(Spatial Distance)와 방향(Orientation)에서 강도 값들이 함께 나타나는 방식을 설명한다. 대비(Contrast), 상관관계(Correlation), 에너지(Energy), 균질성(Homogeneity)과 같은 측정값은 인접 픽셀 사이의 관계를 정량화하여 복잡한 표면 특성을 해석 가능한 수치 기술자(Numerical Descriptor)로 표현할 수 있도록 한다.

로스 질감 에너지(Laws Texture Energy)는 질감 특성화(Texture Characterization)를 위한 필터링 기반 접근 방식(Filtering-based Approach)을 도입한다. 사전에 정의된 일차원 커널(One-dimensional Kernel)을 결합하여 경계(Edge), 점(Spot), 물결 패턴(Ripple), 강도 수준(Intensity Level)과 같은 구조에 반응하는 이차원 필터(Two-dimensional Filter)를 생성한다. 이러한 필터 응답(Filter Response)에서 도출된 지역 에너지 측정값(Local Energy Measurement)은 질감 특성에 대한 간결한 표현을 제공하며, 다중 필터 시각 표현(Multi-filter Visual Representation)의 초기 형태를 보여준다.

지역 통계 필터(Local Statistical Filter)는 평균(Mean), 분산(Variance), 엔트로피(Entropy), 첨도(Kurtosis)와 같은 측정값을 통해 이미지 영역에 대한 추가적인 정보를 제공한다. 평균 강도(Mean Intensity)는 평균적인 밝기를 설명하고, 분산은 지역적 산포(Local Dispersion)를 측정한다. 엔트로피는 강도 분포(Intensity Distribution) 내의 불확실성(Uncertainty)을 나타내며, 첨도는 분포 형태(Distribution Shape)의 특정 측면을 설명한다. 이러한 특징은 원시 픽셀 값만으로 식별하기 어려운 미세한 이상 현상(Subtle Anomaly)을 드러낼 수 있다.

가보르 필터(Gabor Filter)는 공간적 국소화(Spatial Localization)와 주파수 및 방향 선택성(Frequency and Orientation Selectivity)을 결합한다는 점에서 특히 중요하다. 가보르 필터는 선호하는 공간 주파수(Spatial Frequency)와 방향에 일치하는 시각 패턴에 강하게 반응한다. 다양한 스케일(Scale)과 방향으로 구성된 필터 뱅크(Filter Bank)를 구축함으로써 컴퓨터 비전 시스템은 복잡한 질감과 방향성 패턴(Directional Pattern)에 대한 구조화된 표현을 생성할 수 있다.

웨이블릿 변환(Wavelet Transform)은 다중 해상도 분해(Multi-resolution Decomposition)를 통해 시각 분석을 확장한다. 단일 공간 스케일(Spatial Scale)에서 이미지를 분석하는 대신, 웨이블릿 기법은 정보를 서로 다른 해상도(Resolution)와 주파수 특성에 대응하는 성분(Component)으로 분리한다. 이를 통해 거친 구조(Coarse Structure)와 미세한 세부 정보(Fine Detail)를 동시에 분석할 수 있으며, 잡음 제거(Noise Reduction), 이미지 압축(Image Compression), 질감 인식(Texture Recognition), 결함 검출(Defect Detection)과 관련된 응용 분야를 지원한다.

주파수 영역 분석(Frequency-domain Analysis)은 시각 정보에 대한 상호 보완적인 관점을 제공한다. 고속 푸리에 변환(Fast Fourier Transform, FFT)과 이산 코사인 변환(Discrete Cosine Transform, DCT)은 직접적인 공간 강도 값(Spatial Intensity Value)이 아닌 주파수 성분(Frequency Component)의 조합을 통해 이미지를 표현한다. 저주파 성분(Low-frequency Component)은 일반적으로 완만하게 변화하는 구조를 설명하는 반면, 고주파 성분(High-frequency Component)은 급격한 전이(Rapid Transition), 미세한 세부 정보, 특정 형태의 잡음을 포착한다.

대역 통과 필터링(Bandpass Filtering)은 컴퓨터 비전 시스템이 특정 주파수 범위(Frequency Range)를 강조하면서 다른 범위를 억제할 수 있도록 한다. 이러한 기능은 의미 있는 구조가 식별 가능한 공간 주파수 대역(Spatial Frequency Band)에 존재할 때 특히 유용하다. 산업 검사에서는 반복적인 표면 패턴(Periodic Surface Pattern), 가공 흔적(Machining Mark), 작은 결함(Small Defect)이 서로 다른 주파수 특성을 나타낼 수 있으며, 적절하게 설계된 필터를 통해 이러한 특징의 구분 가능성(Distinguishability)을 향상시킬 수 있다.

가우시안 피라미드(Gaussian Pyramid)는 점진적으로 평활화(Smoothing)되고 다운샘플링(Downsampling)된 이미지 표현을 생성함으로써 다중 스케일 이미지 분석(Multi-scale Image Analysis)에 대한 체계적인 접근 방식을 제공한다. 객체와 시각 구조는 카메라 거리(Camera Distance), 이미지 해상도(Image Resolution), 환경 조건(Environmental Condition)에 따라 서로 다른 크기로 나타날 수 있다. 다중 스케일 처리(Multi-scale Processing)는 이러한 변화를 처리하며 현대적인 계층적 CNN 아키텍처(Hierarchical CNN Architecture)의 중요한 개념적 토대를 제공한다.

SIFT(Scale-Invariant Feature Transform), SURF(Speeded-Up Robust Features), ORB(Oriented FAST and Rotated BRIEF), BRIEF(Binary Robust Independent Elementary Features), BRISK(Binary Robust Invariant Scalable Keypoints)와 같은 지역 특징 검출기 및 기술자(Local Feature Detector and Descriptor)는 특징적인 이미지 영역을 표현하고 서로 다른 관측 결과 사이에서 비교하는 방법을 보여준다. 이러한 방법은 계산 효율성(Computational Efficiency), 스케일 강건성(Scale Robustness), 회전 처리(Rotation Handling), 정합 정확도(Matching Accuracy) 측면에서 서로 다른 절충 관계(Trade-off)를 제공한다. 이들은 이미지 정합(Image Registration), 시각적 위치 추정(Visual Localization), 로봇 인식(Robotic Perception), 삼차원 재구성(Three-dimensional Reconstruction)에서 여전히 중요하다.

DAISY와 밀집 SIFT(Dense SIFT)와 같은 밀집 기술자(Dense Descriptor)는 개별적으로 선택된 관심점(Interest Point)을 넘어 특징 추출의 범위를 확장한다. 일정한 간격으로 표본화된 이미지 위치에서 지역 표현(Local Representation)을 계산함으로써 이러한 방법은 보다 넓은 공간적 범위(Spatial Coverage)를 유지한다. 이러한 접근 방식은 입력 이미지의 전체 공간 차원(Spatial Dimension)에 걸쳐 지역 응답(Local Response)이 체계적으로 생성되는 합성곱 특징 맵(Convolutional Feature Map)과 중요한 개념적 연결 관계를 제공한다.

고전적 필터 뱅크 아키텍처(Classical Filter Bank Architecture)는 전통적인 특징 공학과 현대 딥러닝 사이의 관계를 더욱 명확하게 보여준다. 렁-말릭(Leung-Malik, LM) 및 MR8(Maximum Response 8)과 같은 필터 뱅크는 서로 다른 공간 구조, 스케일, 방향을 가진 필터들을 결합한다. 이러한 필터들의 집합적 응답(Collective Response)은 상호 보완적인 시각적 특성을 포착하는 다차원 특징 표현(Multidimensional Feature Representation)을 생성하며, 이는 합성곱 계층 내부의 다중 출력 채널(Multiple Output Channels) 구성 방식과 유사하다.

조향 가능 필터(Steerable Filter)는 사전에 정의된 기저 필터(Basis Filter)의 조합을 통해 서로 다른 방향의 응답을 합성하는 기능을 제공한다. 이러한 수학적 구조는 가능한 모든 방향에 대한 응답을 독립적으로 계산하지 않고도 효율적인 방향성 분석(Directional Analysis)을 수행할 수 있도록 한다. 이러한 기본 원리는 회전 인식 신경망(Rotation-aware Neural Network), 기하학적 딥러닝(Geometric Deep Learning), 구조화된 합성곱 표현(Structured Convolutional Representation)과 관련된 현대 연구에서도 여전히 중요하다.

고전적 컴퓨터 비전은 많은 실제 응용 분야에서 대규모 신경망(Large-scale Neural Network)이나 방대한 학습 데이터셋(Training Dataset)이 반드시 필요하지 않다는 점에서 여전히 가치를 가진다. 시각적 특성이 충분히 이해되고 환경 조건이 통제되는 경우, 신중하게 설계된 이미지 처리 알고리즘(Image Processing Algorithm)은 비교적 낮은 계산 자원 요구량(Computational Requirement)으로 신뢰할 수 있는 결과를 제공할 수 있다. 이러한 장점은 임베디드 시스템(Embedded System), 산업 자동화(Industrial Automation), 자원 제약형 엣지 장치(Resource-constrained Edge Device)에서 특히 중요하다.

해석 가능성(Interpretability)은 고전적 접근 방식의 또 다른 주요 장점이다. 엔지니어는 개별 필터 응답, 통계적 측정값(Statistical Measurement), 임계값(Threshold Value), 중간 특징 표현(Intermediate Feature Representation)을 검토하여 의사결정이 어떠한 과정을 통해 이루어졌는지 이해할 수 있다. 수작업으로 설계된 시스템 역시 예상하지 못한 조건에서 실패할 수 있지만, 명시적인 계산 구조는 체계적인 디버깅(Systematic Debugging)과 실패 분석(Failure Analysis)을 보다 용이하게 만드는 경우가 많다.

고전적 컴퓨터 비전의 한계는 시각 환경(Visual Environment)에 조명(Illumination), 시점(Viewpoint), 변형(Deformation), 배경 복잡성(Background Complexity), 객체 외관(Object Appearance)의 상당한 변화가 존재할 때 명확하게 드러난다. 고정된 특징 표현(Fixed Feature Representation)은 관련 패턴의 다양성을 충분히 포착하지 못할 수 있다. 딥러닝은 데이터로부터 특징 표현을 직접 최적화함으로써 이러한 한계 중 상당 부분을 해결하지만, 그 효과는 여전히 학습 품질(Training Quality)과 일반화 능력(Generalization Capability)에 의존한다.

현대 시각 지능은 수작업 설계 표현(Handcrafted Representation)과 학습된 표현(Learned Representation)을 상호 배타적인 대안으로 취급하기보다는 통합함으로써 점차 더 많은 이점을 얻고 있다. 고전적 필터는 전처리(Preprocessing), 입력 채널 확장(Input Channel Expansion), 이미지 품질 평가(Image Quality Assessment), 특징 강화(Feature Enhancement), 후처리(Post-processing)를 지원할 수 있다. 이후 신경망은 수작업으로 설계된 특징의 표현 능력을 넘어서는 복잡한 관계를 포착하는 고수준 표현(High-level Representation)을 학습할 수 있다.

궁극적으로 고전적 컴퓨터 비전이 중요한 이유는 시각 정보가 어떻게 변환(Transformation), 분해(Decomposition), 표현(Representation), 해석(Interpretation)될 수 있는지에 대한 체계적인 이해를 확립하기 때문이다. 색상 공간(Color Space), 기울기(Gradient), 질감 기술자(Texture Descriptor), 통계적 특징(Statistical Feature), 주파수 변환(Frequency Transform), 다중 스케일 표현(Multi-scale Representation), 필터 뱅크(Filter Bank)에 대한 학습은 합성곱 신경망을 이해하고 효율적이며 해석 가능하고 물리적 지식에 기반한 시각 지능 시스템(Physically Informed Visual Intelligence System)을 개발하는 데 필요한 개념적 토대를 제공한다.

## 02.01 Pre Deep Learning Computer Vision History

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

딥러닝 이전의 컴퓨터 비전 역사(Pre-Deep Learning Computer Vision History)는 시각적 관측(Visual Observation)을 기계가 해석할 수 있는 계산적 표현(Computational Representation)으로 변환하기 위한 지속적인 노력을 반영한다. 대규모 신경망(Large-scale Neural Network)이 실용화되기 훨씬 이전부터 연구자들은 수학적 연산(Mathematical Operation), 기하학적 모델(Geometric Model), 통계적 측정(Statistical Measurement), 명시적으로 설계된 특징(Explicitly Designed Feature)을 통해 인간의 시각 인식(Human Visual Perception)의 특정 측면을 재현하는 방법을 연구하였다.

디지털 이미지 처리(Digital Image Processing)의 기초는 컴퓨터가 이미지를 수치적으로 표현할 수 있게 된 1950년대와 1960년대에 형성되었다. 이미지는 강도 값(Intensity Value)으로 구성된 이차원 배열(Two-dimensional Array)로 취급되었으며, 이를 통해 시각 정보(Visual Information)에 수학적 연산을 직접 적용할 수 있게 되었다. 초기 연구는 이미지 향상(Image Enhancement), 잡음 제거(Noise Reduction), 이미지 복원(Image Restoration), 기본적인 시각 구조(Elementary Visual Structure)의 추출에 집중하였다.

1960년대에 컴퓨터 비전(Computer Vision)은 인공지능(Artificial Intelligence) 내부의 독립적인 연구 분야로 발전하기 시작하였다. 연구자들은 객체 인식(Object Recognition), 장면 해석(Scene Interpretation), 공간적 관계(Spatial Relationship)의 이해가 가능한 시스템을 구축하고자 하였다. 초기 접근 방식은 기하학적 기술(Geometric Description), 기호적 표현(Symbolic Representation), 수작업으로 정의된 규칙(Manually Defined Rule)에 주로 의존하였으며, 이는 당시 기호주의 인공지능(Symbolic Artificial Intelligence)의 광범위한 영향을 반영하였다.

1966년 매사추세츠 공과대학교(Massachusetts Institute of Technology, MIT)에서 진행된 여름 비전 프로젝트(Summer Vision Project)는 초기 컴퓨터 비전 연구에 대한 야심 찬 기대를 보여주었다. 연구자들은 처음에 자연 이미지(Natural Image)를 해석하는 문제의 복잡성을 과소평가하였다. 이후 연구를 통해 조명(Illumination), 시점(Viewpoint), 객체의 기하학적 구조(Object Geometry), 가림(Occlusion), 배경 조건(Background Condition)의 변화로 인해 시각적 이해(Visual Understanding)가 예상보다 훨씬 어려운 문제라는 사실이 밝혀졌다.

1970년대에 연구자들은 원시 이미지(Raw Image)를 직접 해석하기보다는 중간 시각 표현(Intermediate Visual Representation)을 추출하는 것이 중요하다는 사실을 점차 인식하였다. 경계(Edge), 모서리(Corner), 선(Line), 영역(Region), 기하학적 기본 요소(Geometric Primitive)는 시각 처리(Visual Processing)의 핵심 구성 요소가 되었다. 이러한 표현은 이미지 데이터(Image Data)의 복잡성을 감소시키고 객체 인식과 장면 해석을 지원할 수 있는 구조화된 정보(Structured Information)를 제공하였다.

경계 검출(Edge Detection)은 고전적 컴퓨터 비전(Classical Computer Vision)에서 가장 초기부터 발전한 영향력 있는 연구 분야 중 하나였다. 로버츠(Roberts), 프리윗(Prewitt), 소벨(Sobel)과 같은 연산자(Operator)는 공간 미분(Spatial Derivative)을 근사하여 중요한 강도 변화(Intensity Variation)를 식별하였다. 이러한 연산자의 계산 구조(Computational Structure)는 비교적 작은 합성곱 커널(Convolution Kernel)을 통해 의미 있는 지역 정보(Local Information)를 추출할 수 있음을 보여주었으며, 이후 합성곱 신경망(Convolutional Neural Network, CNN)의 핵심이 되는 원리를 확립하였다.

인간의 시각 인식(Human Visual Perception)에 대한 연구 역시 계산적 비전(Computational Vision)의 발전에 영향을 미쳤다. 시각 피질(Visual Cortex)에 대한 연구에서는 특정 생물학적 뉴런(Biological Neuron)이 경계, 방향(Orientation), 공간 패턴(Spatial Pattern)에 선택적으로 반응한다는 사실을 밝혀냈다. 이러한 관찰 결과는 기본적인 시각 구조를 점진적으로 결합하여 객체와 장면에 대한 보다 복잡한 표현을 생성하는 계층적 시각 처리(Hierarchical Visual Processing)에 대한 연구를 촉진하였다.

데이비드 마(David Marr)는 1970년대 후반과 1980년대 초반에 영향력 있는 시각 인식 계산 프레임워크(Computational Framework for Vision)를 제시하였다. 그의 접근 방식은 초기 스케치(Primal Sketch), 2.5차원 스케치(Two-and-a-half-dimensional Sketch), 삼차원 객체 표현(Three-dimensional Object Representation)을 포함하는 서로 다른 시각 표현 수준(Level of Visual Representation)을 구분하였다. 이러한 프레임워크는 원시 감각 관측(Raw Sensory Observation)을 물리적 환경(Physical Environment)에 대한 점진적으로 구조화된 기술(Structured Description)로 변환하는 과정을 강조하였다.

스케일 공간 이론(Scale-space Theory)은 1980년대에 이루어진 또 다른 중요한 발전이었다. 연구자들은 시각 구조가 단일 해상도(Single Resolution)에서 항상 신뢰성 있게 해석될 수 있는 것은 아니라는 사실을 인식하였다. 가우시안 평활화(Gaussian Smoothing)와 이미지 피라미드(Image Pyramid)는 여러 공간 스케일(Spatial Scale)에서 이미지를 분석하기 위한 체계적인 메커니즘(Mechanism)을 제공하였다. 이러한 개념은 스케일 인식 특징 추출(Scale-aware Feature Extraction), 계층적 표현(Hierarchical Representation), 다중 해상도 컴퓨터 비전 시스템(Multi-resolution Computer Vision System)의 기반을 확립하였다.

1986년에 도입된 캐니 경계 검출기(Canny Edge Detector)는 수학적으로 구조화된 특징 추출(Mathematically Structured Feature Extraction) 분야에서 중요한 발전을 나타냈다. 캐니(Canny)는 검출 품질(Detection Quality), 위치 정확도(Localization Accuracy), 중복 응답의 제한(Limited Multiple Responses)과 관련된 기준을 중심으로 경계 검출 문제를 정식화하였다. 평활화(Smoothing), 기울기 계산(Gradient Computation), 비최대 억제(Non-maximum Suppression), 히스테리시스 임계값 처리(Hysteresis Thresholding)를 결합한 이러한 방식은 신중하게 설계된 다단계 시각 처리(Multi-stage Visual Processing)의 효과를 보여주었다.

1970년대와 1980년대를 거치면서 색상 분석(Color Analysis)은 컴퓨터 비전에서 점차 중요한 구성 요소로 발전하였다. 연구자들은 색채 정보(Chromatic Information)와 밝기 관련 정보(Brightness-related Information)를 분리하는 대안적인 색상 표현(Alternative Color Representation)을 연구하였다. HSV, CIELAB, YCbCr과 같은 색상 공간(Color Space)은 시각 데이터를 서로 다른 수학적 방식으로 구성할 수 있도록 하였으며, 분할(Segmentation), 객체 식별(Object Identification), 이미지 압축(Image Compression), 색상 측정(Color Measurement)과 관련된 응용 분야를 지원하였다.

질감 분석(Texture Analysis) 역시 경계나 색상만으로 충분히 설명할 수 없는 시각적 특성을 연구하는 과정에서 중요한 연구 방향으로 발전하였다. 1973년에 소개된 하라릭 질감 특징(Haralick Texture Feature)은 회색조 동시 발생 행렬(Gray-level Co-occurrence Matrix, GLCM)을 사용하여 공간적 강도 관계(Spatial Intensity Relationship)를 특성화하였다. 이러한 통계적 표현(Statistical Representation)은 표면 패턴(Surface Pattern), 규칙성(Regularity), 대비(Contrast), 구조적 구성(Structural Organization)을 정량적으로 설명할 수 있도록 하였다.

1980년대에는 필터링 기반 질감 분석(Filtering-based Texture Analysis)이 점차 많은 관심을 받기 시작하였다. 로스 질감 에너지(Laws Texture Energy) 기법은 사전에 정의된 합성곱 커널(Predefined Convolution Kernel)을 사용하여 경계(Edge), 점(Spot), 물결 패턴(Ripple)과 같은 특징적인 패턴을 추출하였다. 가보르 필터(Gabor Filter)는 공간적으로 국소화된 주파수 및 방향 분석(Spatially Localized Frequency and Orientation Analysis)을 제공함으로써 여러 스케일에 걸쳐 방향성 구조(Directional Structure)와 반복 패턴(Repeated Pattern)을 포착하는 특징 표현을 구성할 수 있도록 하였다.

주파수 영역 기법(Frequency-domain Method)은 공간 이미지 처리 기법(Spatial Image-processing Technique)과 함께 발전하였다. 푸리에 분석(Fourier Analysis)은 이미지를 공간 주파수 성분(Spatial Frequency Component)으로 표현할 수 있도록 하였으며, 이산 코사인 변환(Discrete Cosine Transform, DCT)은 특히 이미지 압축 분야에서 중요한 역할을 수행하였다. 이러한 변환은 필터링(Filtering), 이미지 향상(Enhancement), 복원(Restoration), 효율적인 표현(Efficient Representation)을 지원하기 위해 시각 정보를 대안적인 수학적 영역(Alternative Mathematical Domain)으로 재구성할 수 있음을 보여주었다.

웨이블릿 이론(Wavelet Theory)은 1980년대와 1990년대에 주파수 기반 이미지 분석(Frequency-based Image Analysis)의 기능을 확장하였다. 전통적인 푸리에 표현(Fourier Representation)과 달리 웨이블릿 변환(Wavelet Transform)은 공간적 국소화(Spatial Localization)와 다중 해상도 주파수 분석(Multi-resolution Frequency Analysis)을 동시에 지원하였다. 거친 구조(Coarse Structure)와 미세한 세부 정보(Fine Detail)를 구분할 수 있는 능력은 이미지 압축, 잡음 제거(Denoising), 질감 특성화(Texture Characterization), 국소적 이상 현상 검출(Localized Abnormality Detection)에서 중요한 가치를 제공하였다.

1990년대에는 상호 보완적인 시각 응답(Complementary Visual Response)을 결합하는 방법에 대한 연구가 진행되면서 필터 뱅크 아키텍처(Filter Bank Architecture)가 점차 중요해졌다. 이러한 시스템은 단일 필터(Single Filter)에 의존하는 대신 서로 다른 방향, 주파수, 공간 스케일을 가진 커널 집합(Kernel Collection)을 사용하였다. 렁-말릭(Leung-Malik, LM)과 이후 등장한 MR8(Maximum Response 8)과 같은 필터 뱅크는 질감 인식(Texture Recognition)을 위한 다차원 수작업 설계 표현(Multidimensional Handcrafted Representation)의 효과를 보여주었다.

지역 특징 검출(Local Feature Detection)은 1980년대 후반과 1990년대에 크게 발전하였다. 1988년에 소개된 해리스 모서리 검출기(Harris Corner Detector)는 여러 방향에서 중요한 강도 변화가 발생하는 이미지 위치를 식별하였다. 이러한 특징점(Distinctive Point)은 이미지 대응(Image Correspondence), 움직임 추정(Motion Estimation), 객체 추적(Object Tracking), 기하학적 재구성(Geometric Reconstruction)을 위한 신뢰성 높은 후보를 제공하였으며, 컴퓨터 비전 시스템이 서로 다른 관측 결과 사이의 관계를 확립할 수 있도록 하였다.

데이비드 로우(David Lowe)가 1999년에 소개하고 2004년에 추가적으로 발전시킨 스케일 불변 특징 변환(Scale-Invariant Feature Transform, SIFT)은 지역 특징 표현(Local Feature Representation) 분야의 중요한 발전을 나타냈다. SIFT는 스케일 공간 특징점 검출(Scale-space Keypoint Detection), 방향 할당(Orientation Assignment), 지역 기울기 기술자(Local Gradient Descriptor)를 결합하였다. 이미지 스케일과 회전(Rotation)의 변화에 대한 강건성(Robustness)은 SIFT가 객체 인식, 이미지 정합(Image Registration), 삼차원 재구성(Three-dimensional Reconstruction)에서 매우 영향력 있는 기술로 자리 잡도록 하였다.

2000년대 초반에 고전적 컴퓨터 비전은 수작업 설계 특징(Handcrafted Feature)과 통계적 머신러닝(Statistical Machine Learning)을 점차 통합하기 시작하였다. 2001년에 소개된 비올라-존스 객체 검출 프레임워크(Viola-Jones Object Detection Framework)는 하르 유사 특징(Haar-like Feature), 적분 이미지(Integral Image), 에이다부스트(AdaBoost), 계단식 분류기(Cascaded Classifier)를 결합하였다. 이러한 아키텍처는 계산 효율적인 특징 추출(Computationally Efficient Feature Extraction)과 학습 기반 분류(Learned Classification)가 실용적인 실시간 얼굴 검출(Real-time Face Detection)을 지원할 수 있음을 보여주었다.

지역 이진 패턴(Local Binary Pattern, LBP)은 1990년대와 2000년대 초반에 질감 표현(Texture Representation)을 위한 또 다른 영향력 있는 접근 방식으로 발전하였다. LBP는 주변 픽셀(Neighboring Pixel)과 중심 픽셀(Central Pixel) 사이의 이진 비교(Binary Comparison)를 통해 지역적 강도 관계(Local Intensity Relationship)를 부호화하였다. 계산적 단순성(Computational Simplicity)과 특정 조명 변환(Illumination Transformation)에 대한 강건성은 LBP가 질감 분류(Texture Classification), 얼굴 인식(Facial Recognition), 자원 제약형 시각 처리(Resource-constrained Visual Processing) 응용 분야에서 매력적인 기술이 되도록 하였다.

2005년 나브니트 달랄(Navneet Dalal)과 빌 트릭스(Bill Triggs)가 사람 검출(Human Detection)을 위해 소개한 방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG)은 구조화된 기울기 표현(Structured Gradient Representation)의 효과를 보여주었다. HOG는 공간 셀(Spatial Cell) 내부에서 지역 기울기 방향(Local Gradient Orientation)을 누적하고 인접 영역에 걸쳐 정규화(Normalization)를 적용하였다. 서포트 벡터 머신(Support Vector Machine, SVM)과 결합된 HOG는 딥러닝이 해당 분야를 지배하기 이전에 널리 알려진 보행자 검출(Pedestrian Detection) 접근 방식으로 자리 잡았다.

이후의 연구는 지역 특징 추출 및 정합(Local Feature Extraction and Matching)의 계산 효율성(Computational Efficiency)을 향상시키는 데 집중하였다. 2006년에 소개된 고속 강건 특징(Speeded-Up Robust Features, SURF)은 특징 계산(Feature Computation)을 가속하기 위해 근사 연산(Approximation)과 적분 이미지를 활용하였다. 이후 BRIEF(Binary Robust Independent Elementary Features), ORB(Oriented FAST and Rotated BRIEF), BRISK(Binary Robust Invariant Scalable Keypoints)는 효율적인 이진 기술자(Binary Descriptor)와 관련 검출 전략(Detection Strategy)을 도입하여 보다 빠른 이미지 대응이 요구되는 모바일 컴퓨팅(Mobile Computing)과 로봇 인식(Robotic Perception) 분야를 지원하였다.

밀집 특징 추출(Dense Feature Extraction) 역시 선택된 관심점(Interest Point)이 항상 충분한 공간적 범위(Spatial Coverage)를 제공하지는 못한다는 사실이 인식되면서 점차 중요해졌다. 밀집 SIFT(Dense SIFT)와 DAISY는 일정한 간격으로 표본화된 이미지 위치에 걸쳐 기술자(Descriptor)를 생성하였다. 이러한 접근 방식은 인식 및 대응 작업(Recognition and Correspondence Task)을 지원하는 동시에 현대 합성곱 신경망에서 생성되는 공간적으로 분포된 특징 맵(Spatially Distributed Feature Map)과 개념적 유사성을 확립하였다.

2000년대 후반에 이르러 고전적 컴퓨터 비전 시스템은 일반적으로 전처리(Preprocessing), 특징 추출(Feature Extraction), 특징 집계(Feature Aggregation), 차원 축소(Dimensionality Reduction), 분류(Classification)의 여러 단계를 결합하였다. 시각 단어 주머니(Bag of Visual Words, BoVW), 주성분 분석(Principal Component Analysis, PCA), 서포트 벡터 머신, 앙상블 분류기(Ensemble Classifier)와 같은 방법은 수작업으로 설계된 시각 측정값(Handcrafted Visual Measurement)을 인식에 적합한 표현으로 변환하였다. 시스템 성능(System Performance)은 특징 선택(Feature Selection)과 파이프라인 설계(Pipeline Design)에 크게 의존하였다.

상당한 기술적 성과에도 불구하고 수작업 설계 접근 방식(Handcrafted Approach)은 복잡하고 변화가 심한 시각 환경(Visual Environment)에 적용될 때 한계에 직면하였다. 특정 질감, 형태, 조명 조건을 위해 설계된 특징은 다양한 데이터셋(Dataset)에 걸쳐 충분히 일반화(Generalization)되지 못하는 경우가 많았다. 엔지니어는 새로운 객체 범주(Object Category)나 운영 조건(Operating Condition)을 도입할 때 특징 추출기(Feature Extractor)를 재설계하거나 임계값(Threshold)을 조정하고 추가적인 기술자를 결합해야 하는 경우가 빈번하였다.

시각 인식을 위한 신경망 기반 접근 방식(Neural Network-based Approach)은 이러한 역사적 기간의 상당 부분에 걸쳐 존재하였다. 1980년에 소개된 네오코그니트론(Neocognitron)은 계층적 시각 인식(Hierarchical Visual Recognition)을 탐구하였으며, 르넷(LeNet)은 손글씨 숫자 인식(Handwritten Digit Recognition)을 위한 학습 가능한 합성곱 아키텍처(Trainable Convolutional Architecture)를 입증하였다. 그러나 제한적인 계산 자원(Computational Resource), 학습 데이터(Training Data), 최적화 능력(Optimization Capability)은 복잡한 시각 인식 문제에 보다 깊은 신경망(Deeper Neural Network)을 광범위하게 적용하는 데 제약으로 작용하였다.

2012년 이미지넷 경진대회(ImageNet Competition)에서 알렉스넷(AlexNet)이 거둔 성공은 컴퓨터 비전 역사에서 중요한 전환점(Turning Point)을 형성하였다. 대규모 데이터셋(Large-scale Dataset), GPU 가속(GPU Acceleration), 개선된 학습 기법(Training Technique), 보다 깊은 합성곱 아키텍처(Deeper Convolutional Architecture)는 데이터로부터 계층적 특징(Hierarchical Feature)을 직접 학습하는 방식의 장점을 입증하였다. 이러한 전환은 연구의 우선순위를 수작업으로 시각 기술자를 설계하는 방식에서 종단 간 표현 학습 시스템(End-to-end Representation Learning System)을 최적화하는 방향으로 점진적으로 변화시켰다.

그럼에도 불구하고 딥러닝은 고전적 컴퓨터 비전이 확립한 수학적 토대(Mathematical Foundation)를 무효화하지 않았다. 합성곱(Convolution), 공간 필터링(Spatial Filtering), 기울기 분석(Gradient Analysis), 방향 선택성(Orientation Selectivity), 다중 스케일 처리(Multi-scale Processing), 특징 집계(Feature Aggregation)는 현대 아키텍처에서도 여전히 핵심적인 개념으로 유지되고 있다. 고전적 기법은 이미지 전처리(Image Preprocessing), 기하학적 추정(Geometric Estimation), 산업 검사(Industrial Inspection), 로봇 위치 추정(Robotic Localization), 계산 효율적인 엣지 응용 분야(Computationally Efficient Edge Application)도 지속적으로 지원하고 있다.

따라서 딥러닝 이전 컴퓨터 비전의 역사적 발전(Historical Development)은 현대 시각 지능(Modern Visual Intelligence)을 이해하기 위한 필수적인 배경을 제공한다. 이러한 역사는 연구자들이 색상(Color), 경계(Edge), 질감(Texture), 공간적 관계(Spatial Relationship), 주파수 특성(Frequency Characteristics)에 대한 수학적 표현을 어떻게 점진적으로 발전시켜 왔는지를 보여준다. 이러한 성과는 현대 합성곱 신경망(Contemporary Convolutional Neural Network)과 하이브리드 시각 인식 시스템(Hybrid Visual Perception System)이 등장할 수 있도록 하는 개념적·공학적 토대(Conceptual and Engineering Foundation)를 확립하였다.

## 02.02 Image Channels and Feature Expansion

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

이미지 채널(Image Channel)은 컴퓨터 비전(Computer Vision)에서 시각 정보(Visual Information)를 구성하는 근본적인 구조 중 하나이다. 디지털 이미지(Digital Image)는 반드시 픽셀 강도(Pixel Intensity)로 구성된 단일 이차원 배열(Two-dimensional Array)로 제한되는 것은 아니다. 대신 관측된 장면(Observed Scene)의 특정 측면을 설명하는 여러 공간적으로 정렬된 채널(Spatially Aligned Channel)로 구성될 수 있다. 이러한 채널은 집합적으로 시각 분석(Visual Analysis)과 특징 추출(Feature Extraction)을 지원하는 다차원 표현(Multidimensional Representation)을 제공한다.

회색조 이미지(Grayscale Image)는 일반적으로 각 공간적 위치(Spatial Location)의 강도를 나타내는 단일 채널(Single Channel)을 포함한다. 반면 일반적인 RGB 이미지는 적색(Red), 녹색(Green), 청색(Blue) 성분에 대응하는 세 개의 채널을 포함한다. 각각의 채널은 동일한 공간 영역(Spatial Region)에 대한 서로 다른 수치적 기술(Numerical Description)을 제공한다. 이러한 채널을 결합함으로써 컴퓨터 비전 시스템은 색채 관계(Chromatic Relationship), 강도 변화(Intensity Variation), 객체 경계(Object Boundary), 표면 특성(Surface Characteristics)을 분석할 수 있다.

수학적 관점(Mathematical Perspective)에서 다중 채널 이미지(Multi-channel Image)는 높이(Height), 너비(Width), 채널(Channel) 차원으로 구성된 삼차원 텐서(Three-dimensional Tensor)로 표현할 수 있다. 공간 해상도(Spatial Resolution)가 640×480 픽셀인 RGB 이미지는 공간적으로 정렬된 세 개의 강도 행렬(Intensity Matrix)을 포함한다. 채널 차원(Channel Dimension)은 이미지의 공간 해상도와 독립적으로 각 픽셀 위치에서 이용할 수 있는 서로 다른 측정값(Measurement) 또는 파생 표현(Derived Representation)의 개수를 결정한다.

특징 확장(Feature Expansion)의 개념은 기존 시각 정보로부터 추가적인 채널을 생성함으로써 전통적인 이미지 표현(Image Representation)을 확장한다. 컴퓨터 비전 시스템은 원래의 RGB 성분만을 처리하는 대신 변환된 색상 성분(Transformed Color Component), 공간 미분(Spatial Derivative), 통계적 측정값(Statistical Measurement), 질감 응답(Texture Response), 주파수 관련 특징(Frequency-related Feature)을 계산할 수 있다. 이러한 추가 채널은 원시 픽셀 값(Raw Pixel Value)으로부터 직접 구분하기 어려운 시각적 특성을 강조한다.

물리적으로 획득된 채널(Physically Acquired Channel)과 계산적으로 파생된 채널(Computationally Derived Channel) 사이에는 중요한 차이가 존재한다. 물리적으로 획득된 채널은 가시광선(Visible Light), 적외선 복사(Infrared Radiation), 깊이 정보(Depth Information)와 같은 센서 측정값(Sensor Measurement)에서 비롯된다. 계산적으로 파생된 채널은 기존 측정값에 수학적 변환(Mathematical Transformation)을 적용하여 생성된다. 파생 채널(Derived Channel)은 독립적인 새로운 센서 관측값을 추가하지는 않지만, 기존 정보를 특정 분석 작업(Analytical Task)에 더욱 적합한 표현으로 재구성할 수 있다.

색상 공간 변환(Color Space Transformation)은 이미지 채널 확장(Image Channel Expansion)을 위한 가장 일반적인 접근 방식 중 하나이다. RGB 채널은 가산 색상 성분(Additive Color Component)을 설명하지만, 색채 특성(Chromatic Characteristics)과 밝기 변화(Brightness Variation)를 명시적으로 분리하지는 않는다. HSV, LAB, YCbCr 또는 반대색 표현(Opponent Color Representation)으로의 변환은 동일한 시각 정보를 대안적인 방식으로 구성하며, 후속 알고리즘(Subsequent Algorithm)이 특정 색상 관계(Color Relationship)나 강도 특성(Intensity Characteristics)에 집중할 수 있도록 한다.

예를 들어 RGB 이미지는 기존 RGB 채널에 대응하는 HSV 및 LAB 채널을 연결(Concatenation)함으로써 9채널 표현(Nine-channel Representation)으로 확장할 수 있다. 이 경우 각각의 공간적 위치는 세 개가 아닌 아홉 개의 수치 값(Numerical Value)으로 표현된다. 이러한 표현에는 중복되는 정보(Overlapping Information)가 포함되어 있지만, 서로 다른 수학적 구조는 색상 분할(Color Segmentation), 재료 식별(Material Identification), 표면 검사(Surface Inspection), 미세한 외관 차이(Subtle Appearance Difference)의 인식을 단순화할 수 있다.

반대색 표현(Opponent Color Representation)은 이미지 채널을 확장하기 위한 또 다른 유용한 메커니즘(Mechanism)을 제공한다. 개별 색상 성분을 독립적으로 표현하는 대신, 반대색 표현은 적색과 녹색(Red versus Green), 청색과 황색(Blue versus Yellow)과 같이 서로 대립하는 색상 사이의 관계를 강조한다. 이러한 변환은 특정 형태의 채널 중복성(Channel Redundancy)을 감소시키고 시각 인식(Visual Perception)과 객체 판별(Object Discrimination)에 특히 중요한 색채 차이(Chromatic Difference)를 강조할 수 있다.

공간 미분 연산(Spatial Derivative Operation)은 지역적 강도 변화(Local Intensity Variation)를 설명하는 추가적인 채널을 도입한다. 수평 및 수직 기울기 채널(Horizontal and Vertical Gradient Channel)은 소벨(Sobel) 또는 샤르(Scharr) 연산자를 사용하여 생성할 수 있으며, 라플라시안 필터링(Laplacian Filtering)은 이차 공간 변화(Second-order Spatial Variation)에 대한 정보를 제공한다. 이러한 파생 채널은 객체 경계, 표면 불연속성(Surface Discontinuity), 미세한 구조적 세부 정보(Fine Structural Detail)를 강조하므로 절대 밝기(Absolute Brightness)보다 기하학적 특성(Geometric Characteristics)이 중요한 응용 분야에서 유용하다.

기울기 크기(Gradient Magnitude)와 기울기 방향(Gradient Orientation) 역시 독립적인 특징 채널(Feature Channel)로 표현할 수 있다. 기울기 크기는 지역적 강도 변화의 정도를 설명하는 반면, 기울기 방향은 변화가 발생하는 방향을 설명한다. 이러한 수치를 원래의 강도 또는 색상 채널과 결합함으로써 컴퓨터 비전 시스템은 외관 정보(Appearance Information)와 방향성 구조(Directional Structure)에 동시에 접근할 수 있다. 이러한 표현은 형태 분석(Shape Analysis), 윤곽 검출(Contour Detection), 구조 검사(Structural Inspection)에서 특히 중요하다.

질감 기반 채널 확장(Texture-based Channel Expansion)은 색상이나 기울기 채널만으로 충분히 표현하기 어려운 지역적 공간 배열(Local Spatial Arrangement)에 대한 정보를 제공한다. 지역 이진 패턴(Local Binary Pattern, LBP), 로스 질감 에너지(Laws Texture Energy), 가보르 필터 응답(Gabor Filter Response)은 이미지 전체에 걸쳐 계산되어 공간 특징 맵(Spatial Feature Map)을 생성할 수 있다. 이러한 맵은 재료 분류(Material Classification)와 결함 인식(Defect Recognition)을 지원하는 반복 구조(Repetitive Structure), 표면 거칠기(Surface Roughness), 방향성 패턴(Directional Pattern), 지역적 강도 관계(Local Intensity Relationship)를 특성화한다.

통계적 특징 확장(Statistical Feature Expansion)은 이미지의 지역적 이웃 영역(Local Image Neighborhood) 내에서 계산된 측정값을 기반으로 채널을 도입한다. 지역 평균(Local Mean), 분산(Variance), 엔트로피(Entropy), 첨도(Kurtosis)는 각각 독립적인 공간 맵(Spatial Map)으로 표현될 수 있다. 이러한 통계적 채널(Statistical Channel)은 밝기 분포(Brightness Distribution), 강도 산포(Intensity Dispersion), 지역적 불확실성(Local Uncertainty), 분포 특성(Distribution Characteristics)을 설명한다. 이러한 채널의 통합은 비정상적인 질감(Unusual Texture), 표면 불균일성(Surface Inconsistency), 국소적 이상 현상(Localized Abnormality)이 존재하는 영역의 식별 능력을 향상시킬 수 있다.

필터 뱅크(Filter Bank)는 여러 상호 보완적인 특징 채널(Complementary Feature Channel)을 생성하기 위한 체계적인 메커니즘을 제공한다. 필터 뱅크는 서로 다른 시각 구조(Visual Structure), 공간 주파수(Spatial Frequency), 방향(Orientation), 스케일(Scale)에 반응하도록 설계된 여러 사전 정의 필터(Predefined Filter)로 구성된다. 각각의 필터를 입력 이미지(Input Image)에 적용하면 대응하는 응답 맵(Response Map)이 생성된다. 이러한 맵은 채널 차원을 따라 연결되어 지역적 시각 특성(Local Visual Characteristics)에 대한 더욱 풍부한 표현을 구성할 수 있다.

가보르 필터 뱅크(Gabor Filter Bank)는 채널 확장이 방향성 및 주파수 의존적 패턴(Frequency-dependent Pattern)에 대한 민감도(Sensitivity)를 어떻게 증가시킬 수 있는지를 보여준다. 여러 방향과 공간 주파수를 포함하는 가보르 필터 집합(Gabor Filter Collection)은 단일 회색조 이미지로부터 다수의 응답 채널(Response Channel)을 생성한다. 예를 들어 여덟 개의 방향과 네 개의 공간 주파수로 구성된 필터 뱅크는 각각의 조합에서 하나의 응답을 유지할 경우 총 32개의 응답 맵을 생성하며, 지역적 질감 구조(Local Texture Structure)에 대한 상세한 표현을 제공한다.

다중 스케일 특징 확장(Multi-scale Feature Expansion)은 의미 있는 시각 구조가 서로 다른 공간 해상도에서 나타날 수 있다는 문제를 해결한다. 가우시안 피라미드(Gaussian Pyramid), 웨이블릿 변환(Wavelet Transform), 스케일 의존적 필터링(Scale-dependent Filtering)은 여러 세부 수준(Level of Detail)에서 이미지를 분석할 수 있도록 한다. 서로 다른 스케일에서 파생된 특징은 공간적으로 정렬되고 확장된 표현(Expanded Representation)으로 결합될 수 있으며, 이를 통해 후속 알고리즘은 거친 구조(Coarse Structure)와 미세한 시각적 세부 정보(Fine Visual Detail)에 모두 접근할 수 있다.

주파수 영역 변환(Frequency-domain Transformation)은 특징 확장에 대한 또 다른 관점을 제공한다. 푸리에 변환(Fourier Transform)과 이산 코사인 변환(Discrete Cosine Transform, DCT)의 계수(Coefficient)는 이미지 내부의 공간 주파수 분포(Spatial Frequency Distribution)를 설명한다. 주파수 선택적 필터링(Frequency-selective Filtering)을 수행한 후 역변환(Inverse Transformation)을 적용하면 특정 주파수 대역(Frequency Band)을 강조하는 공간적으로 정렬된 채널을 생성할 수 있다. 이러한 표현은 주기적 패턴(Periodic Pattern), 미세한 표면 결함(Fine Surface Defect), 저주파 조명 변화(Low-frequency Illumination Variation), 고주파 구조적 세부 정보(High-frequency Structural Detail)를 구분하는 데 유용하다.

채널 확장은 고전적 머신러닝(Classical Machine Learning)의 특징 공학(Feature Engineering) 개념과 밀접하게 관련되어 있다. 엔지니어는 대상 객체(Target Object)와 운영 환경(Operating Environment)의 예상 특성에 따라 변환 방법을 선택한다. 예를 들어 표면 검사 시스템(Surface Inspection System)은 색상 채널(Color Channel), 기울기 크기, 지역 분산(Local Variance), 가보르 응답(Gabor Response)을 결합할 수 있다. 이렇게 생성된 표현은 분류(Classification) 또는 검출(Detection)이 수행되기 이전에 도메인 지식(Domain Knowledge)을 시각 처리 파이프라인(Visual Processing Pipeline)에 직접 통합한다.

그러나 채널 수를 증가시키는 것이 자동으로 인식 성능(Recognition Performance)의 향상으로 이어지는 것은 아니다. 파생 채널에는 중복 정보(Redundant Information)가 포함될 수 있으며, 센서 잡음(Sensor Noise)을 증폭시키거나 관련성이 낮은 패턴(Irrelevant Pattern)을 도입할 수도 있다. 과도한 특징 확장은 계산 요구량(Computational Requirement), 메모리 소비량(Memory Consumption), 후속 학습 문제의 차원성(Dimensionality)을 증가시킨다. 따라서 효과적인 특징 공학은 표현의 풍부함(Representational Richness), 계산 효율성(Computational Efficiency), 개별 채널의 판별 가치(Discriminative Value) 사이에서 균형을 유지해야 한다.

서로 다른 특성을 가진 시각 특징(Heterogeneous Visual Feature)을 결합할 때 채널 정규화(Channel Normalization)는 점차 중요해진다. RGB 값, 기울기 크기, 엔트로피 측정값(Entropy Measurement), 필터 응답은 서로 상당히 다른 수치 범위(Numerical Range)와 통계적 분포(Statistical Distribution)를 가질 수 있다. 적절한 정규화(Normalization)가 이루어지지 않으면 수치적 크기가 큰 특징이 후속 계산에 불균형적으로 큰 영향을 미칠 수 있다. 일관된 스케일링(Scaling)과 정규화는 확장된 채널 표현 전체에서 각 특징의 기여도(Contribution)가 균형을 유지하도록 지원한다.

확장된 채널의 공간 정렬(Spatial Alignment) 역시 중요하다. 특징을 직접 연결하는 경우 각각의 채널은 동일한 물리적 위치(Physical Location) 또는 이미지 위치(Image Location)에 대응해야 한다. 다운샘플링(Downsampling), 이웃 영역 필터링(Neighborhood Filtering), 다중 해상도 분해(Multi-resolution Decomposition)를 포함하는 변환은 서로 다른 공간 차원(Spatial Dimension)이나 경계 효과(Boundary Effect)를 생성할 수 있다. 따라서 대응하는 특징 값(Feature Value) 사이의 의미 있는 관계를 유지하기 위해 적절한 크기 조정(Resizing), 보간(Interpolation), 패딩(Padding), 좌표 정렬(Coordinate Alignment)이 필요하다.

합성곱 신경망(Convolutional Neural Network, CNN)에서 채널 차원은 여러 시각 표현을 통합하기 위한 자연스러운 메커니즘을 제공한다. 합성곱 커널(Convolution Kernel)은 입력 채널(Input Channel) 전체의 정보를 처리하고 각각의 기여도를 결합하여 출력 특징 맵(Output Feature Map)을 생성한다. 사전에 정의된 변환에 전적으로 의존하는 고전적 시스템과 달리 CNN은 최적화(Optimization)를 통해 합성곱 가중치(Convolutional Weight)를 학습함으로써 대상 작업(Target Task)에 유용한 채널 조합(Channel Combination)을 신경망이 결정할 수 있도록 한다.

수작업 설계 채널 확장(Handcrafted Channel Expansion)은 학습된 합성곱 표현(Learned Convolutional Representation)과 통합될 수도 있다. CNN은 일반적인 RGB 입력만을 사용하는 대신 RGB, 변환된 색상 성분, 기울기, 질감 맵(Texture Map)을 포함하는 확장된 입력 텐서(Expanded Input Tensor)를 입력받을 수 있다. 이러한 접근 방식은 복잡한 관계(Complex Relationship)를 학습할 수 있는 신경망의 능력을 유지하면서 명시적인 도메인 지식을 신경망에 도입한다. 이러한 방식의 효과는 원래의 입력 채널을 사용하는 동등한 모델(Equivalent Model)과의 실험적 비교(Experimental Comparison)를 통해 평가되어야 한다.

궁극적으로 이미지 채널과 특징 확장은 고전적 컴퓨터 비전과 현대 딥러닝(Modern Deep Learning) 사이의 중요한 개념적 연결 관계(Conceptual Connection)를 확립한다. 이러한 개념은 시각 정보가 단일한 고정 이미지 형식(Fixed Image Format)이 아닌 여러 상호 보완적인 수학적 관점(Complementary Mathematical Perspective)을 통해 표현될 수 있음을 보여준다. 채널이 어떻게 생성(Generation), 결합(Combination), 정규화(Normalization), 평가(Evaluation)되는지를 이해하는 것은 효율적이고 해석 가능하며 응용 분야에 특화된 시각 지능 시스템(Application-specific Visual Intelligence System)을 설계하기 위한 기반을 제공한다.

## 02.03 RGB and Color Space Transformations [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

RGB와 색상 공간 변환(Color Space Transformation)은 고전적 컴퓨터 비전(Classical Computer Vision)과 디지털 이미지 처리(Digital Image Processing)의 근본적인 구성 요소이다. 색상 표현(Color Representation)은 시각 정보(Visual Information)가 어떻게 구성되고, 해석되며, 의미 있는 특징(Meaningful Feature)으로 변환되는지를 결정한다. RGB는 디지털 이미지에서 가장 널리 사용되는 표현 방식이지만, 대안적인 색상 공간(Alternative Color Space)은 원래의 색상 채널(Color Channel)로부터 직접 구분하기 어려운 시각적 특성(Visual Characteristics)을 강조할 수 있다.

RGB 색상 모델(RGB Color Model)은 적색(Red), 녹색(Green), 청색(Blue) 성분의 조합을 통해 색상을 표현한다. 이는 서로 다른 강도의 기본색(Primary Color)을 결합하여 광범위한 가시 색상(Visible Color)을 생성하는 가산 혼합(Additive Color Mixing)의 원리를 기반으로 한다. 디지털 카메라(Digital Camera), 컴퓨터 디스플레이(Computer Display), 이미지 처리 라이브러리(Image-processing Library)는 일반적으로 RGB 또는 이와 관련된 채널 배열(Channel Arrangement)을 색상 정보(Color Information)의 기본 표현 방식으로 사용한다.

일반적인 8비트 RGB 이미지(Eight-bit RGB Image)에서 각각의 색상 채널은 0부터 255까지의 정수 값(Integer Value)을 포함한다. 하나의 픽셀(Pixel)은 해당 색상을 집합적으로 설명하는 세 개의 수치 성분(Numerical Component)으로 표현된다. 세 성분의 값이 모두 0이면 결과 색상은 검은색(Black)이 된다. 모든 성분의 값이 255이면 결과 색상은 흰색(White)이 된다. 중간 값의 조합은 서로 다른 색상, 밝기 수준(Brightness Level), 채도 수준(Degree of Saturation)을 표현한다.

계산적 관점(Computational Perspective)에서 RGB 이미지는 높이(Height), 너비(Width), 채널(Channel) 차원을 포함하는 삼차원 텐서(Three-dimensional Tensor)로 표현할 수 있다. 각각의 공간적 위치(Spatial Location)는 적색, 녹색, 청색 값으로 구성된 벡터(Vector)에 대응한다. 이러한 구성은 개별 채널에 독립적으로 또는 여러 채널에 공동으로 수학적 연산(Mathematical Operation)을 적용할 수 있도록 하며, 색상 분석(Color Analysis), 공간 필터링(Spatial Filtering), 특징 추출(Feature Extraction), 이미지 변환(Image Transformation)을 지원한다.

RGB는 광범위하게 사용되고 있음에도 불구하고 컴퓨터 비전의 표현 방식으로서 몇 가지 한계(Limitation)를 가진다. 각각의 채널에는 밝기(Brightness)와 색채 특성(Chromatic Characteristics)에 대한 중복 정보(Overlapping Information)가 포함되어 있다. 객체의 물리적 색상(Physical Color)이 변하지 않더라도 조명 변화(Illumination Variation)는 세 채널의 값에 동시에 영향을 미칠 수 있다. 따라서 조명 조건(Lighting Condition), 노출 설정(Exposure Setting), 환경적 특성(Environmental Characteristics)이 변화할 경우 직접적인 RGB 비교는 신뢰성이 저하될 수 있다.

RGB 값과 물리적 광 강도(Physical Light Intensity) 사이의 관계는 이미지의 부호화 특성(Encoding Characteristics)에도 의존한다. 많은 일반적인 디지털 이미지는 비선형 전달 함수(Nonlinear Transfer Function)를 포함하는 sRGB 색상 공간(sRGB Color Space)을 사용한다. 따라서 부호화된 RGB 값(Encoded RGB Value)은 물리적 광 강도에 직접적으로 비례하지 않는다. 그러므로 조명(Illumination), 복사 측정(Radiometric Measurement), 색상 혼합(Color Mixing)과 관련된 물리적으로 의미 있는 계산을 수행할 때 선형화(Linearization)가 필요할 수 있다.

색상 공간 변환(Color Space Transformation)은 색상 정보를 대안적인 수학적 좌표계(Alternative Mathematical Coordinate System)로 재구성함으로써 표현상의 한계(Representational Limitation)를 해결한다. 색상 변환(Color Transformation)은 원래의 RGB 성분을 특정 시각적 특성(Visual Property)을 강조하도록 설계된 새로운 성분 집합(Component Set)으로 매핑(Mapping)한다. 변환 방식에 따라 이러한 특성에는 밝기, 색도(Chromaticity), 채도(Saturation), 지각적 색상 차이(Perceptual Color Difference), 서로 대립하는 색상 성분(Opposing Color Component) 사이의 관계가 포함될 수 있다.

RGB에서 회색조(Grayscale)로의 변환은 가장 단순한 형태의 색상 공간 변환(Color Space Conversion) 중 하나이다. 세 개의 독립적인 색상 성분을 유지하는 대신 회색조 변환(Grayscale Conversion)은 이러한 성분을 단일 강도 관련 채널(Intensity-related Channel)로 결합한다. 일반적인 변환 방법은 밝기에 대한 인간의 민감도(Human Sensitivity)를 근사하기 위해 적색, 녹색, 청색 성분에 서로 다른 가중치(Weight)를 할당한다. 이러한 방식은 경계 검출(Edge Detection)에 필요한 구조적 정보(Structural Information)의 상당 부분을 유지하면서 계산 복잡도(Computational Complexity)를 감소시킨다.

그러나 회색조 변환은 필연적으로 색채 정보(Chromatic Information)를 손실시킨다. 상당히 다른 색상을 가진 두 객체가 유사한 회색조 강도(Grayscale Intensity)를 나타낼 수 있으며, 이로 인해 강도 기반 알고리즘(Intensity-based Algorithm)만으로는 두 객체를 구분하기 어려울 수 있다. 따라서 엔지니어는 이미지 채널의 수를 감소시키기 전에 색상 정보가 대상 응용 분야(Target Application)와 관련이 있는지를 판단해야 한다. 회색조 표현(Grayscale Representation)은 형태(Shape), 질감(Texture), 구조적 경계(Structural Boundary)가 인식 문제(Recognition Problem)의 주요 요소인 경우 특히 유용하다.

HSV 색상 공간(HSV Color Space)은 색상(Hue), 채도(Saturation), 명도(Value)를 기반으로 하는 대안적인 표현을 제공한다. 색상은 지배적인 색채 범주(Dominant Chromatic Category)를 설명하고, 채도는 색상의 순수도(Degree of Color Purity)를 나타내며, 명도는 RGB 성분 중 최댓값(Maximum RGB Component)에 대응한다. 이러한 특성을 분리함으로써 HSV는 컴퓨터 비전 알고리즘이 기존 RGB 표현보다 색상 특성을 더욱 명시적으로 분석할 수 있도록 하며, 특히 임계값 기반 분할(Threshold-based Segmentation) 응용 분야에서 유용하다.

HSV는 객체의 특징적인 색상(Characteristic Color)에 따라 객체를 식별해야 하는 경우에 빈번하게 사용된다. 분할 알고리즘(Segmentation Algorithm)은 명도의 일정한 변화를 허용하면서 색상과 채도의 허용 범위(Acceptable Range)를 정의할 수 있다. 이러한 접근 방식은 직접적인 RGB 임계값 처리(RGB Thresholding)보다 적당한 밝기 변화에 대해 더 높은 강건성(Robustness)을 제공할 수 있다. 그러나 HSV는 완전한 조명 불변성(Illumination Invariance)을 제공하지 않으며, 채도 또는 신호 강도(Signal Intensity)가 충분히 낮아지면 색상 값이 불안정해진다.

색상의 순환적 특성(Circular Nature of Hue)은 색상 분석 과정에서 추가적인 고려 사항을 발생시킨다. 색상 값(Hue Value)은 색상 순환(Color Cycle) 내부의 각도 위치(Angular Position)를 나타내므로 순환의 시작점과 끝점 부근에서 수치적으로 멀리 떨어진 값들이 시각적으로 유사한 색상에 대응할 수 있다. 적색은 색상 범위(Hue Range)가 순환 경계(Circular Boundary)를 가로지를 수 있다는 점에서 대표적인 사례이다. 따라서 신뢰성 높은 색상 분할(Color Segmentation)을 위해서는 각도 거리(Angular Distance)와 임계값 구간(Threshold Interval)을 적절하게 처리해야 한다.

일반적으로 LAB라고 불리는 CIELAB 색상 공간(CIELAB Color Space)은 색상 사이의 지각적 관계(Perceptual Relationship)를 근사하도록 설계된 표현을 제공한다. L\\\* 성분은 지각적 밝기(Perceptual Lightness)를 설명하며, a\\\*와 b\\\* 성분은 각각 대략적으로 적색-녹색(Red-Green) 및 황색-청색(Yellow-Blue)의 색채 축(Chromatic Axis)을 나타낸다. RGB와 달리 LAB는 밝기와 색채 특성을 보다 명시적으로 분리하여 정량적 색상 비교(Quantitative Color Comparison)와 관련된 응용 분야를 지원한다.

LAB는 미세한 색상 차이(Subtle Color Difference)가 제품 품질(Product Quality)의 변화를 나타낼 수 있는 산업 검사(Industrial Inspection), 재료 분석(Material Analysis), 식품 품질 평가(Food Quality Assessment), 제조 공정(Manufacturing Process)에서 특히 중요하다. 색상 차이는 델타 E(Delta E)와 같은 거리 측정값(Distance Measurement)을 사용하여 정량화할 수 있다. LAB는 근사적인 지각적 균일성(Perceptual Uniformity)을 제공하도록 설계되었지만, 서로 다른 델타 E 계산 공식(Delta E Formulation)은 인간의 색상 지각(Human Color Perception)과 서로 다른 수준의 일치도를 제공한다.

RGB에서 CIELAB로의 변환은 일반적으로 여러 수학적 단계(Mathematical Stage)를 포함한다. 부호화된 RGB 값은 먼저 선형 RGB 성분(Linear RGB Component)으로 변환되며, 이후 CIE XYZ 색상 공간(CIE XYZ Color Space)으로 변환된다. XYZ 성분은 비선형 함수(Nonlinear Function)와 지정된 기준 백색점(Reference White)을 사용하여 LAB 좌표(LAB Coordinate)로 변환된다. 따라서 정확한 변환을 수행하기 위해서는 원래 RGB 색상 공간과 이에 관련된 측색학적 특성(Colorimetric Characteristics)에 대한 이해가 필요하다.

YCbCr 색상 공간(YCbCr Color Space)은 루마 관련 정보(Luma-related Information)를 색차 성분(Chromatic Difference Component)과 분리한다. Y 성분은 루마(Luma)를 나타내며, Cb와 Cr은 각각 청색 차분 색차(Blue-difference Chroma)와 적색 차분 색차(Red-difference Chroma) 정보를 설명한다. 이러한 분리는 구조적 정보와 색채 정보를 서로 다른 계산 우선순위(Computational Priority)에 따라 처리할 수 있기 때문에 디지털 비디오 처리(Digital Video Processing), 이미지 압축(Image Compression), 컴퓨터 비전에서 광범위하게 사용된다.

YCbCr은 밝기 관련 구조(Brightness-related Structure)와 색상 차이를 독립적으로 분석해야 하는 경우 효율적인 시각 특징 추출(Visual Feature Extraction)도 지원한다. 예를 들어 경계 검출은 Y 채널에서 수행하고, 색채 분할(Chromatic Segmentation)은 Cb와 Cr 채널에서 수행할 수 있다. 그러나 변환 계수(Transformation Coefficient)와 수치 범위(Numerical Range)는 부호화 표준(Encoding Standard)에 따라 달라지므로 서로 다른 카메라 또는 비디오 소스(Video Source)에서 획득한 이미지를 처리할 때 일관된 구현(Consistent Implementation)이 필수적이다.

반대색 변환(Opponent Color Transformation)은 RGB 정보를 구성하기 위한 또 다른 접근 방식을 제공한다. 이러한 변환은 적색과 녹색(Red versus Green), 청색과 황색(Blue versus Yellow)과 같이 서로 대립하는 색상 성분 사이의 차이를 강조하는 채널을 구성한다. 일반적으로 추가적인 강도 관련 채널(Intensity-related Channel)은 전체적인 밝기 정보를 보존한다. 반대색 표현(Opponent Color Representation)은 개별 RGB 채널을 독립적으로 분석할 때 상대적으로 명확하게 나타나지 않는 색채 경계(Chromatic Boundary)와 색상 관계(Color Relationship)를 드러낼 수 있다.

정규화된 RGB(Normalized RGB)는 특정 조명 변화에 대한 민감도(Sensitivity)를 감소시키기 위한 계산적으로 단순한 접근 방식이다. 각각의 RGB 성분을 세 성분의 합으로 나누어 절대 강도 값(Absolute Intensity Value)이 아닌 상대적 색상 비율(Relative Color Proportion)을 생성한다. 이상적인 균일 강도 스케일링(Uniform Intensity Scaling) 조건에서 이러한 비율은 변화하지 않는다. 그러나 정규화된 RGB는 어두운 영역(Dark Region)에서 불안정해질 수 있으며, 조명 색상(Illumination Color)의 변화까지 완전하게 보상하지는 못한다.

색상 공간 변환은 수학적 구조(Mathematical Structure)에 따라 광범위하게 분류할 수 있다. 일부 변환은 RGB 성분의 선형 결합(Linear Combination)을 사용하지만, 다른 변환은 비선형 함수, 조건부 계산(Conditional Calculation), 각도 표현(Angular Representation)을 필요로 한다. 선형 변환(Linear Transformation)은 일반적으로 행렬 연산(Matrix Operation)을 사용하여 비교적 간단하게 구현할 수 있다. 비선형 변환(Nonlinear Transformation)은 보다 특화된 표현(Specialized Representation)을 제공할 수 있지만, 불연속성(Discontinuity), 수치적 불안정성(Numerical Instability), 추가적인 계산 요구량(Computational Requirement)을 발생시킬 수 있다.

적절한 색상 공간의 선택은 대상 컴퓨터 비전 문제(Target Computer Vision Problem)의 특성에 의존한다. RGB는 일반적인 이미지 외관(Image Appearance)을 유지하고 사전 학습된 신경망(Pretrained Neural Network)과의 호환성(Compatibility)을 확보하는 데 적합하다. HSV는 직관적인 색상 분할(Intuitive Color Segmentation)에 유용하며, LAB는 지각적 색상 측정(Perceptual Color Measurement)을 지원하고, YCbCr은 루마와 색차 정보의 분리를 제공한다. 모든 시각 인식 작업(Visual Recognition Task)에 대해 보편적으로 최적인 단일 색상 공간은 존재하지 않는다.

실제 구현(Practical Implementation)에서는 채널 순서(Channel Ordering), 수치 정밀도(Numerical Precision), 변환 규약(Conversion Convention)에 대한 세심한 고려가 필요하다. 일반적인 이미지 로딩 작업 흐름(Image-loading Workflow)에서 OpenCV를 포함한 일부 이미지 처리 라이브러리는 RGB가 아닌 BGR 순서를 사용하여 컬러 이미지를 표현한다. 잘못된 채널 순서 가정(Channel Assumption)을 기반으로 변환을 적용하면 부정확한 색상 표현(Erroneous Color Representation)이 생성된다. 따라서 엔지니어는 색상 변환을 더 큰 처리 파이프라인(Processing Pipeline)에 통합하기 전에 입력 형식(Input Format)과 변환 매개변수(Conversion Parameter)를 검증해야 한다.

수치 범위 역시 색상 공간과 소프트웨어 구현(Software Implementation)에 따라 상당한 차이를 나타낸다. RGB는 0부터 255까지의 정수 값 또는 0부터 1까지의 부동소수점 값(Floating-point Value)을 사용할 수 있다. HSV의 색상 성분은 각도 단위(Degree) 또는 압축된 정수 범위(Compressed Integer Range)로 표현될 수 있으며, LAB 성분은 부호 있는 값(Signed Value) 또는 오프셋 정수 부호화(Offset Integer Encoding)를 사용할 수 있다. 임계값(Threshold)을 정의하고, 거리(Distance)를 계산하며, 특징 채널(Feature Channel)을 정규화할 때 이러한 차이를 고려해야 한다.

색상 보정(Color Calibration)과 화이트 밸런스(White Balance)는 일관된 색상 측정(Consistent Color Measurement)이 요구되는 응용 분야에서 중요한 선행 조건(Prerequisite)이다. 카메라 센서(Camera Sensor), 조명 광원(Illumination Source), 노출 설정, 이미지 처리 연산(Image-processing Operation)은 기록된 RGB 값에 영향을 미칠 수 있다. 수학적 색상 변환만으로는 이러한 영상 획득 관련 변화(Acquisition-related Variation)를 제거할 수 없다. 통제된 조명(Controlled Illumination), 기준 색상 표적(Reference Color Target), 적절한 보정 절차(Calibration Procedure)는 변환된 색상 표현의 일관성(Consistency)을 향상시킬 수 있다.

색상 공간 변환은 다중 채널 특징 확장(Multi-channel Feature Expansion)을 위한 기반도 제공한다. RGB를 단일 대안 표현으로 대체하는 대신 엔지니어는 RGB, HSV, LAB, YCbCr, 반대색 채널(Opponent Color Channel)을 연결(Concatenation)하여 확장된 이미지 텐서(Expanded Image Tensor)를 구성할 수 있다. 이러한 접근 방식은 후속 알고리즘(Subsequent Algorithm)에 동일한 시각적 관측(Visual Observation)에 대한 여러 상호 보완적인 수학적 관점(Complementary Mathematical Perspective)을 제공하지만, 동시에 정보 중복성(Redundancy)과 추가적인 계산 비용(Computational Cost)을 발생시킨다.

합성곱 신경망(Convolutional Neural Network, CNN)에서 색상 공간 변환은 전처리 파이프라인(Preprocessing Pipeline)에 통합되거나 특화된 입력 표현(Specialized Input Representation)을 구성하는 데 사용될 수 있다. RGB와 변환된 색상 채널을 모두 입력받는 신경망은 밝기 정보와 색채 정보의 명시적 분리(Explicit Separation)를 통해 이점을 얻을 수 있다. 그럼에도 불구하고 추가적인 채널은 입력 구조(Input Structure)를 변경하므로 사전 학습된 합성곱 계층(Pretrained Convolutional Layer)의 수정, 적절한 정규화(Normalization), 통제된 실험적 검증(Controlled Experimental Validation)이 필요할 수 있다.

색상 변환의 효과(Effectiveness)는 대표적인 운영 조건(Representative Operating Condition)에서 체계적인 비교(Systematic Comparison)를 통해 평가되어야 한다. 관련 실험에서는 분할 정확도(Segmentation Accuracy), 분류 성능(Classification Performance), 조명 변화에 대한 민감도, 계산 지연시간(Computational Latency), 메모리 소비량(Memory Consumption)을 검토할 수 있다. 대안적인 색상 공간을 RGB 기준 모델(RGB Baseline)과 비교함으로써 해당 변환이 단순히 입력 표현의 차원성(Dimensionality)을 증가시키는 것이 아니라 측정 가능한 이점(Measurable Benefit)을 제공하는지를 판단할 수 있다.

궁극적으로 RGB와 색상 공간 변환은 컴퓨터 비전의 효과가 처리 알고리즘(Processing Algorithm)뿐만 아니라 시각 정보의 수학적 표현(Mathematical Representation)에도 의존한다는 사실을 보여준다. 색상 성분이 어떻게 부호화(Encoding), 분리(Separation), 변환(Transformation), 결합(Combination)되는지를 이해하는 것은 수작업 설계 특징 공학(Handcrafted Feature Engineering), 다중 색상 공간 표현(Multi-color-space Representation), 현대 합성곱 신경망 아키텍처(Modern Convolutional Neural Network Architecture)를 이해하고 설계하기 위한 필수적인 토대(Essential Foundation)를 제공한다.

## 02.04 HSV LAB YCbCr and Opponent Color [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

HSV, CIELAB, YCbCr, 반대색 표현(Opponent Color Representation)은 원래 RGB 이미지에 부호화된 시각 정보(Visual Information)에 대한 대안적인 수학적 기술(Mathematical Description)을 제공한다. 각각의 표현은 밝기와 색채 정보의 분리(Separation of Brightness and Chromatic Information), 인간의 색상 지각(Human Color Perception)에 대한 근사, 서로 대립하는 색상 사이의 차이 강조와 같은 서로 다른 분석 목적(Analytical Objective)에 따라 색상 성분(Color Component)을 재구성한다. 이러한 변환은 고전적 시각 특징 공학(Classical Visual Feature Engineering)의 근본적인 요소이다.

HSV 색상 공간(HSV Color Space)은 색상(Hue), 채도(Saturation), 명도(Value)를 통해 시각 정보를 표현한다. 색상은 지배적인 색채 범주(Dominant Chromatic Category)를 식별하고, 채도는 색채 정보(Chromatic Information)의 상대적인 강도를 설명하며, 명도는 RGB 성분 중 최대 강도(Maximum Intensity)를 나타낸다. 이러한 구성은 세 개의 기본 색상 채널(Primary Color Channel)에 분산되어 있는 여러 특성을 분리하기 때문에 RGB에 대한 직관적인 대안(Intuitive Alternative)을 제공한다.

RGB에서 HSV로의 수학적 변환(Mathematical Conversion)은 적색(Red), 녹색(Green), 청색(Blue) 성분 중 최댓값(Maximum Value)과 최솟값(Minimum Value)을 식별하는 과정에서 시작된다. 두 값의 차이는 해당 픽셀(Pixel)의 색채 범위(Chromatic Range)를 결정한다. 명도는 최대 성분에 대응하며, 채도는 최대 성분이 0이 아닌 경우 색채 범위를 최대 성분으로 나누어 계산한다. 색상은 어떤 RGB 성분이 최댓값을 가지는지에 따라 결정된다.

색상(Hue)은 순환 색상 공간(Circular Color Space) 내부의 각도 값(Angular Quantity)으로 표현되며, 일반적으로 0도부터 360도까지의 범위를 가진다. 적색, 녹색, 청색은 각각 대략적으로 0도, 120도, 240도에 대응한다. 색상은 순환적 특성(Circular Characteristic)을 가지므로 0도와 360도에 가까운 값은 유사한 색상을 나타낸다. 따라서 컴퓨터 비전 알고리즘(Computer Vision Algorithm)은 색상 거리(Color Distance)를 계산하거나, 임계값(Threshold)을 정의하거나, 통계적 특징(Statistical Feature)을 구성할 때 이러한 주기적 관계(Periodic Relationship)를 고려해야 한다.

채도(Saturation)는 특정 픽셀이 무채색 표현(Achromatic Representation)과 어느 정도 차이를 나타내는지에 대한 정보를 제공한다. 채도가 높은 픽셀은 강한 색채 특성(Chromatic Characteristics)을 나타내는 반면, 채도가 낮은 픽셀은 회색에 가까운 외관을 나타낸다. 채도가 0에 가까워지면 색상 값의 정의가 불명확해지고 잡음(Noise)에 대한 민감도(Sensitivity)가 증가한다. 따라서 신뢰성 높은 HSV 기반 처리(HSV-based Processing)에서는 색상 의존적 계산(Hue-dependent Calculation)에서 채도가 낮거나 매우 어두운 픽셀을 제외하는 경우가 많다.

HSV는 색상과 채도를 명도와 분리하여 평가할 수 있기 때문에 임계값 기반 색상 분할(Threshold-based Color Segmentation)에서 특히 효과적이다. 예를 들어 산업 검사 시스템(Industrial Inspection System)은 밝기의 적당한 변화를 허용하면서 색상과 채도의 허용 범위(Acceptable Range)를 정의하여 특정 색상을 가진 부품을 식별할 수 있다. 그럼에도 불구하고 그림자(Shadow), 반사(Reflection), 센서 잡음(Sensor Noise), 조명 색상(Illumination Color)의 변화는 여전히 결과적인 분할 정확도(Segmentation Accuracy)에 영향을 미칠 수 있다.

일반적으로 LAB라고 불리는 CIELAB 색상 공간(CIELAB Color Space)은 1976년 국제조명위원회(International Commission on Illumination, CIE)에 의해 표준화되었다. 주요 목적은 색상에 대한 근사적으로 지각적 균일성을 갖는 표현(Approximately Perceptually Uniform Representation)을 제공하는 것이다. 일반적으로 기반이 되는 RGB 표현에 상대적으로 정의되는 RGB 및 HSV와 달리, CIELAB는 표준화된 측색학적 관계(Standardized Colorimetric Relationship)와 지정된 기준 백색점(Reference White)을 기반으로 한다.

LAB는 일반적으로 L\\\*, a\\\*, b\\\*로 표시되는 세 개의 성분으로 구성된다. L\\\* 성분은 지각적 밝기(Perceptual Lightness)를 나타내며, 일반적으로 검은색에 해당하는 0부터 기준 백색에 해당하는 100까지의 범위를 가진다. a\\\* 성분은 녹색에서 적색으로 이어지는 색채 축(Chromatic Axis)을 설명하며, b\\\* 성분은 청색에서 황색으로 이어지는 축을 설명한다. 중성색(Neutral Color)은 대략적으로 0에 해당하는 a\\\* 및 b\\\* 값을 가진다.

RGB에서 LAB로의 변환은 여러 수학적 연산(Mathematical Operation)을 필요로 한다. 일반적인 sRGB 이미지의 경우 먼저 비선형 RGB 부호화(Nonlinear RGB Encoding)를 제거하여 선형 RGB 값(Linear RGB Value)을 획득한다. 이러한 값은 색상 변환 행렬(Color Transformation Matrix)을 통해 CIE XYZ 삼자극 좌표(CIE XYZ Tristimulus Coordinate)로 변환된다. 이후 XYZ 성분은 기준 백색점에 대해 정규화(Normalization)되며, 구간별 비선형 함수(Piecewise Nonlinear Function)를 통해 처리되어 LAB 성분을 생성한다.

LAB의 중요한 장점 중 하나는 정량적 색상 차이 측정(Quantitative Color Difference Measurement)을 지원할 수 있다는 것이다. 가장 단순한 델타 E 공식(Delta E Formulation)은 삼차원 LAB 공간 내부의 두 지점 사이에 존재하는 유클리드 거리(Euclidean Distance)를 계산한다. CIE94 및 CIEDE2000을 포함하는 보다 발전된 공식은 서로 다른 색상 영역(Color Region)에서 발생하는 지각적 민감도(Perceptual Sensitivity)의 변화를 보상한다. 이러한 측정값은 일관된 색상 품질 평가(Consistent Color Quality Assessment)가 요구되는 응용 분야에서 광범위하게 사용된다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 LAB는 변색(Discoloration), 재료 불균일성(Material Inconsistency), 코팅 결함(Coating Defect), 제품 외관(Product Appearance)의 미세한 변화에 대한 검출을 지원할 수 있다. 지각적 밝기와 색채 성분(Chromatic Component)의 분리는 엔지니어가 절대적인 RGB 차이(Absolute RGB Difference)에만 의존하지 않고 색상 편차(Color Deviation)를 분석할 수 있도록 한다. 그러나 정확한 측정은 여전히 카메라 보정(Camera Calibration), 통제된 조명(Controlled Illumination), 적절한 기준 색상 조건(Reference Color Condition)에 의존한다.

YCbCr 색상 공간(YCbCr Color Space)은 밝기 관련 정보(Brightness-related Information)와 색채 정보를 분리하기 위한 또 다른 접근 방식을 제공한다. 이는 Y 또는 보다 정확하게는 Y\'로 표시되는 루마 성분(Luma Component)과 Cb 및 Cr로 표시되는 두 개의 색차 성분(Color Difference Component)으로 구성된다. Cb 성분은 스케일링된 청색 차분 정보(Scaled Blue-difference Information)를 나타내며, Cr은 스케일링된 적색 차분 정보(Scaled Red-difference Information)를 나타낸다. 이러한 구조는 디지털 비디오(Digital Video)와 이미지 압축(Image Compression)에서 특히 중요하다.

YCbCr은 일반적으로 비선형적으로 부호화된 RGB 성분(Nonlinearly Encoded RGB Component)으로부터 가중 결합(Weighted Combination)과 스케일링된 색차(Scaled Color Difference)를 통해 파생된다. 변환에 사용되는 계수(Coefficient)는 BT.601, BT.709, BT.2020과 같은 관련 부호화 표준(Encoding Standard)에 따라 달라진다. 이러한 표준은 관련 색상 시스템(Color System)과 의도된 비디오 응용 분야(Video Application)의 차이를 반영하여 RGB 성분과 루마 성분 사이의 서로 다른 관계를 정의한다.

YCbCr의 주요 공학적 장점(Engineering Advantage)은 색차 서브샘플링(Chroma Subsampling)과의 호환성(Compatibility)이다. 인간의 시각 인식(Human Visual Perception)은 일반적으로 색채 정보에서 발생하는 동일한 수준의 변화보다 밝기의 미세한 공간적 변화(Fine Spatial Variation)에 더욱 민감하다. 따라서 비디오 및 이미지 압축 시스템은 더 높은 루마 해상도(Luma Resolution)를 유지하면서 색차 성분(Chroma Component)의 공간 해상도(Spatial Resolution)를 감소시킬 수 있으며, 이는 4:2:2 및 4:2:0과 같은 일반적인 형식(Format)에서 확인할 수 있다.

고전적 컴퓨터 비전(Classical Computer Vision)에서 YCbCr은 구조적 특성(Structural Characteristics)과 색채 특성의 독립적인 처리를 가능하게 한다. 경계 검출(Edge Detection), 기울기 분석(Gradient Analysis), 질감 추출(Texture Extraction)은 Y 채널에서 수행할 수 있으며, 색상 분할(Color Segmentation)과 색채 분류(Chromatic Classification)는 Cb 및 Cr 채널을 사용할 수 있다. 이러한 분리는 처리 파이프라인(Processing Pipeline)을 단순화할 수 있지만, 압축 이미지(Compressed Image)의 감소된 색차 해상도(Chroma Resolution)는 미세한 색상 경계 검출(Fine Color Boundary Detection)의 정확도를 제한할 수 있다.

YCbCr 구현(Implementation)에서는 수치 범위(Numerical Range)와 채널 규약(Channel Convention)에 대한 세심한 고려가 필요하다. 전체 범위 부호화(Full-range Encoding)와 제한 범위 부호화(Limited-range Encoding)는 루마 및 색차 값을 서로 다르게 표현하며, 소프트웨어 라이브러리(Software Library)는 YCrCb와 같은 대안적인 채널 배열(Channel Arrangement)을 사용할 수 있다. 잘못된 변환 계수(Conversion Coefficient), 오프셋(Offset), 채널 순서(Channel Ordering)를 적용하면 후속 분할, 특징 추출(Feature Extraction), 정량적 색상 분석(Quantitative Color Analysis)에 영향을 미치는 체계적 오차(Systematic Error)가 발생할 수 있다.

반대색 표현(Opponent Color Representation)은 개념적으로 인간 색각(Human Color Vision)의 반대 과정 이론(Opponent-process Theory)에서 비롯된다. 적색, 녹색, 청색 성분을 독립적으로 설명하는 대신 이러한 표현은 서로 대립하는 색채 신호(Opposing Chromatic Signal) 사이의 관계를 강조한다. 일반적인 반대색 축(Opponent Color Axis)은 적색-녹색 차이(Red-Green Difference)와 청색-황색 차이(Blue-Yellow Difference)를 설명하며, 전체적인 강도 또는 밝기 관련 정보를 나타내는 무채색 성분(Achromatic Component)을 함께 포함한다.

빈번하게 사용되는 계산적 반대색 변환(Computational Opponent Color Transformation)은 적색과 녹색 성분의 차이로부터 첫 번째 채널을 구성하고, 적색과 녹색 성분의 결합값을 청색 성분과 비교하여 두 번째 채널을 구성하며, 세 성분의 합으로부터 세 번째 채널을 구성한다. 적절한 정규화 계수(Normalization Factor)를 적용하면 이러한 변환 축(Transformation Axis)을 정규 직교(Orthonormal) 상태로 구성할 수 있으며, 이를 통해 RGB 정보를 상호 보완적인 성분(Complementary Component)으로 분해하는 수학적으로 구조화된 표현을 제공할 수 있다.

반대색 채널(Opponent Color Channel)은 색채 대비(Chromatic Contrast)가 절대적인 색상 값(Absolute Color Value)보다 강한 판별 정보(Discriminative Information)를 제공하는 경우 특히 유용하다. 예를 들어 적색-녹색 반대색 채널(Red-Green Opponent Channel)은 전체적인 밝기 수준(Brightness Level)이 유사한 경우에도 붉은색 계열 표면과 녹색 계열 표면 사이의 경계를 강조할 수 있다. 이러한 표현은 색상 기반 객체 인식(Color-based Object Recognition), 시각적 현저성 추정(Visual Saliency Estimation), 재료 판별(Material Discrimination), 색채 경계 검출(Chromatic Edge Detection)을 지원할 수 있다.

LAB와 반대색 표현은 모두 서로 대립하는 색상과 관련된 색채 축을 포함하지만, 두 표현의 수학적 기반(Mathematical Foundation)은 서로 다르다. CIELAB는 표준화된 측색학적 변환(Standardized Colorimetric Transformation)과 비선형 지각적 관계(Nonlinear Perceptual Relationship)를 통합하는 반면, 단순한 계산적 반대색 표현은 주로 RGB 성분의 선형 결합(Linear Combination)을 사용한다. 후자의 경우 일반적으로 더 적은 연산을 필요로 하지만, 본질적으로 지각적으로 균일한 색상 거리(Perceptually Uniform Color Distance)를 제공하지는 않는다.

따라서 네 가지 색상 표현(Color Representation)은 서로 다른 분석 요구사항(Analytical Requirement)을 충족한다. HSV는 직관적인 색채 범주(Intuitive Chromatic Category)와 편리한 임계값 처리를 제공하며, LAB는 지각적 특성을 고려한 색상 비교(Perceptually Motivated Color Comparison)를 지원한다. YCbCr은 효율적인 처리를 위해 루마와 색차를 분리하며, 반대색 표현은 색채 대비를 강조한다. 각각의 적합성(Suitability)은 대상 작업(Target Task), 영상 획득 조건(Acquisition Condition), 계산 자원(Computational Resource), 요구되는 측정 정확도(Measurement Accuracy) 수준에 의존한다.

이러한 표현을 확장된 특징 텐서(Expanded Feature Tensor)로 결합하는 경우 적절한 정규화(Appropriate Normalization)가 필수적이다. 색상은 순환적 특성을 가지며, LAB의 색채 성분은 음수 값(Negative Value)을 포함할 수 있고, YCbCr은 부호화 오프셋(Encoding Offset)을 포함할 수 있으며, 반대색 채널은 빈번하게 부호 있는 응답(Signed Response)을 포함한다. 이러한 특성을 고려하지 않고 모든 채널을 수치적으로 동등하게 취급하면 특징 거리(Feature Distance)가 왜곡되고 후속 학습 알고리즘(Learning Algorithm)의 효과가 감소할 수 있다.

고전적 특징 추출 기법(Classical Feature Extraction Method)과의 통합은 대안적인 색상 공간(Alternative Color Space)의 분석적 가치를 더욱 확장한다. 소벨 기울기(Sobel Gradient)는 LAB 색채 채널에서 독립적으로 계산할 수 있으며, 질감 기술자(Texture Descriptor)는 YCbCr의 Y 성분에서 작동할 수 있고, 지역 통계 필터(Local Statistical Filter)는 반대색 응답(Opponent Color Response)을 특성화할 수 있다. 이러한 조합은 컴퓨터 비전 시스템이 상호 보완적인 수학적 표현(Complementary Mathematical Representation)을 통해 구조적 특성과 색채 특성을 포착할 수 있도록 한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)에서 HSV, LAB, YCbCr, 반대색 채널은 대안적인 입력(Alternative Input) 또는 추가적인 수작업 설계 특징(Handcrafted Feature)으로 활용될 수 있다. 시각적 특성의 명시적 분리(Explicit Separation)는 특히 학습 데이터(Training Data)가 제한된 특화 응용 분야(Specialized Application)에서 유용한 귀납적 편향(Inductive Bias)을 도입할 수 있다. 그러나 확장된 표현은 입력 차원성(Input Dimensionality), 전처리 비용(Preprocessing Cost), 잠재적 중복성(Potential Redundancy)도 증가시키므로 체계적인 실험적 평가(Systematic Experimental Evaluation)가 필요하다.

궁극적으로 HSV, LAB, YCbCr, 반대색 표현에 대한 이해는 효과적인 다중 색상 공간 컴퓨터 비전 시스템(Multi-color-space Computer Vision System)을 설계하기 위한 필수적인 기반(Essential Foundation)을 제공한다. 이러한 변환은 독립적인 시각적 관측(Independent Visual Observation)을 생성하는 것이 아니라 서로 다른 특성을 강조하기 위해 기존 정보를 재구성한다. 이러한 표현의 적절한 선택(Selection)과 통합(Integration)은 고전적 색상 특징 공학(Classical Color Feature Engineering)과 현대 학습 기반 시각 표현(Modern Learned Visual Representation) 사이의 실용적인 연결 관계(Practical Connection)를 확립한다.

## 02.05 Multi Color Space Representations [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

다중 색상 공간 표현(Multi-color-space Representation)은 색상에 대한 여러 수학적 기술(Mathematical Description)을 하나의 통합된 시각 표현(Unified Visual Representation)으로 결합하는 특징 공학(Feature Engineering) 접근 방식이다. 컴퓨터 비전 시스템(Computer Vision System)은 RGB에만 의존하는 대신 HSV, CIELAB, YCbCr, 반대색 성분(Opponent Color Component)을 통합할 수 있다. 각각의 색상 공간(Color Space)은 서로 다른 시각적 특성(Visual Characteristics)을 강조하여 동일한 이미지에 대한 상호 보완적인 관점(Complementary Perspective)을 제공하고, 보다 특화된 시각 분석(Visual Analysis)을 지원한다.

여러 색상 공간을 결합하는 동기는 개별 색상 표현(Individual Color Representation)의 한계에서 비롯된다. RGB는 일반적인 색상 정보(Color Information)를 보존하지만 밝기(Brightness)와 색채 특성(Chromatic Characteristics)을 명시적으로 분리하지 않는다. HSV는 직관적인 색상 범주(Intuitive Color Category)를 제공하고, LAB는 지각적 색상 비교(Perceptual Color Comparison)를 지원하며, YCbCr은 루마(Luma)와 색차(Chroma)를 분리한다. 이러한 표현을 결합하면 후속 알고리즘(Subsequent Algorithm)이 관련된 시각적 관계(Visual Relationship)에 더욱 쉽게 접근할 수 있다.

수학적 관점(Mathematical Perspective)에서 다중 색상 공간 표현은 일반적으로 원래의 공간 차원(Spatial Dimension)을 유지하면서 이미지 텐서(Image Tensor)의 채널 차원(Channel Dimension)을 확장한다. 세 개의 채널을 포함하는 RGB 이미지는 여러 대안적인 색상 공간(Alternative Color Space)으로 변환될 수 있으며, 각각의 변환은 추가적인 채널을 생성한다. RGB, HSV, LAB, YCbCr, 세 개의 성분으로 구성된 반대색 표현을 연결(Concatenation)하면 동일한 공간적 관측(Spatial Observation)을 설명하는 15채널 텐서(Fifteen-channel Tensor)가 생성된다.

채널 확장(Channel Expansion)은 표현의 차원성(Dimensionality)을 증가시키지만 독립적인 센서 정보(Independent Sensor Information)를 생성하지는 않는다. 모든 변환된 채널(Transformed Channel)은 결정론적 수학 연산(Deterministic Mathematical Operation)을 통해 원래의 RGB 측정값(RGB Measurement)으로부터 파생된다. 이러한 채널의 주요 가치는 기존 정보를 더욱 쉽게 해석(Interpretation), 분리(Separation), 분류(Classification)할 수 있는 형태로 재구성하는 데 있다. 이러한 차이를 이해하는 것은 다중 색상 공간 특징 공학(Multi-color-space Feature Engineering)의 실질적인 이점을 평가할 때 필수적이다.

확장된 표현(Expanded Representation)의 RGB 성분은 원래의 외관 정보(Appearance Information)를 보존하고 기존 이미지 처리 연산(Conventional Image-processing Operation)과의 호환성(Compatibility)을 유지한다. RGB 성분을 포함하면 후속 알고리즘이 변환된 특징(Transformed Feature)에 전적으로 의존하지 않고 적색(Red), 녹색(Green), 청색(Blue) 성분 사이의 원래 관계에 접근할 수 있다. 또한 RGB는 추가적인 색상 채널의 효과를 실험적으로 평가할 수 있는 유용한 기준선(Baseline)을 제공한다.

HSV 채널은 색상(Hue), 채도(Saturation), 명도(Value)에 대한 명시적인 정보를 제공한다. 이러한 성분은 객체 범주(Object Category)가 특징적인 색상(Characteristic Color)과 관련되어 있거나 분할(Segmentation)이 적당한 밝기 변화를 허용해야 하는 경우 특히 유용하다. 그러나 채도나 강도(Intensity)가 낮은 영역에서는 색상 값이 불안정해진다. 다중 색상 공간 시스템(Multi-color-space System)은 다른 색상 공간에서 획득한 대안적인 색채 측정값(Chromatic Measurement)과 밝기 관련 측정값(Brightness-related Measurement)을 통합함으로써 이러한 한계를 보완할 수 있다.

LAB 채널은 밝기와 색채 차이(Chromatic Difference)에 대한 지각적 특성을 고려한 기술(Perceptually Motivated Description)을 도입한다. L\\\* 성분은 지각적 밝기(Perceptual Lightness)에 대한 정보를 제공하며, a\\\*와 b\\\* 성분은 각각 대략적으로 적색-녹색(Red-Green) 및 황색-청색(Yellow-Blue)의 색채 관계를 설명한다. 이러한 채널을 포함하면 재료 인식(Material Recognition), 제품 품질 평가(Product Quality Assessment), 표면 검사(Surface Inspection), 변색 검출(Discoloration Detection)과 관련된 응용 분야에서 미세한 색상 차이(Subtle Color Difference)를 더욱 쉽게 분석할 수 있다.

YCbCr은 루마 관련 구조(Luma-related Structure)와 색채 차이가 명시적으로 분리된 표현을 제공한다. Y 채널은 구조 분석(Structural Analysis)을 지원할 수 있으며, Cb와 Cr은 색상 차이에 대한 상호 보완적인 정보를 제공한다. 이러한 구성은 시각적 관측(Visual Observation)이 디지털 비디오 시스템(Digital Video System)에서 비롯되거나 구조적 특징(Structural Feature)과 색채 특성을 서로 다른 처리 연산(Processing Operation)을 통해 분석해야 하는 경우 특히 유용하다.

반대색 채널(Opponent Color Channel)은 절대적인 기본 색상 값(Absolute Primary Color Value)보다 서로 대립하는 색상 성분 사이의 대비(Contrast)를 강조한다. 이러한 표현은 개별 RGB 채널에서 상대적으로 명확하게 나타나지 않는 색채 경계(Chromatic Boundary)를 드러낼 수 있다. 반대색 채널을 포함하는 것은 인접한 재료(Neighboring Material)를 구분하거나, 색상 전이(Color Transition)를 식별하거나, 일반적인 강도 변화(Intensity Variation)가 아닌 색채 차이와 관련된 방향성 구조(Directional Structure)를 추출하는 경우 유용하다.

중요한 설계 고려 사항(Design Consideration) 중 하나는 사용 가능한 모든 색상 채널을 유지할 것인지, 아니면 선택된 성분만을 결합할 것인지를 결정하는 것이다. 간결한 표현(Compact Representation)은 RGB와 함께 HSV의 색상 및 채도, LAB의 색채 성분, YCbCr의 루마를 포함할 수 있다. 선택적 채널 통합(Selective Channel Integration)은 작업 관련 정보(Task-relevant Information)를 보존하면서 중복성(Redundancy), 계산 요구량(Computational Requirement), 후속 특징 추출(Feature Extraction) 또는 분류 단계의 차원성을 감소시킬 수 있다.

다중 색상 공간 표현을 구성하기 위해서는 일관된 변환 절차(Consistent Conversion Procedure)가 필요하다. 모든 변환은 채널 순서(Channel Ordering), 수치 정밀도(Numerical Precision), 색상 부호화(Color Encoding)가 검증되고 올바르게 해석된 입력 데이터(Input Data)에 대해 수행되어야 한다. 예를 들어 BGR 형식으로 로딩된 이미지는 적절한 변환 규약(Conversion Convention)을 사용하여 처리해야 한다. 이 단계에서 잘못된 가정을 적용하면 체계적인 색상 오차(Systematic Color Error)가 전체 확장 표현으로 전파될 수 있다.

서로 다른 색상 공간은 서로 다른 수치 범위(Numerical Range)와 통계적 분포(Statistical Distribution)를 사용하므로 채널 정규화(Channel Normalization)가 필수적이다. RGB 성분은 0부터 255까지의 범위를 가질 수 있으며, LAB의 밝기는 일반적으로 0부터 100까지의 범위를 가지고, 반대색 채널은 부호 있는 값(Signed Value)을 포함할 수 있다. 이러한 성분을 정규화(Normalization) 없이 결합하면 수치적 크기가 큰 특징이 거리 계산(Distance Calculation), 최적화 과정(Optimization Process), 통계적 학습 알고리즘(Statistical Learning Algorithm)을 지배할 수 있다.

색상(Hue)은 선형 값(Linear Quantity)이 아닌 순환 값(Circular Quantity)을 나타내므로 특화된 처리가 필요하다. 직접적인 수치 정규화(Numerical Normalization)는 순환 경계(Circular Boundary)의 양쪽에 위치한 색상 값 사이의 근접성(Proximity)을 보존하지 못한다. 실용적인 대안은 색상을 사인(Sine)과 코사인(Cosine) 성분을 통해 표현하는 것이다. 이러한 변환은 각도 관계(Angular Relationship)를 보존하는 동시에 다른 색상 측정값과 통합할 수 있는 두 개의 연속적인 특징 채널(Continuous Feature Channel)을 도입한다.

특징 확장 과정(Feature Expansion Process) 전체에서 공간 정렬(Spatial Alignment) 역시 유지되어야 한다. 연결된 표현(Concatenated Representation)의 모든 채널은 동일한 픽셀 위치(Pixel Location) 또는 대응하는 물리적 영역(Physical Region)을 설명해야 한다. 색상 변환은 일반적으로 공간 차원을 보존하지만, 색차 서브샘플링(Chroma Subsampling), 크기 조정(Resizing), 이웃 영역 기반 처리(Neighborhood-based Processing)는 정렬 차이(Alignment Difference)를 발생시킬 수 있다. 따라서 서로 다른 특성을 가진 처리 파이프라인(Heterogeneous Processing Pipeline)에서 생성된 특징을 통합할 때 일관된 보간(Interpolation)과 좌표 처리(Coordinate Handling)가 필요하다.

다중 색상 공간 표현은 개별 채널에 고전적 특징 추출 연산자(Classical Feature Extraction Operator)를 적용함으로써 직접적인 색상 변환 이상의 수준으로 확장될 수 있다. 기울기 크기(Gradient Magnitude), 경계 응답(Edge Response), 지역 분산(Local Variance), 엔트로피(Entropy), 질감 기술자(Texture Descriptor)는 선택된 색상 성분에 대해 독립적으로 계산할 수 있다. 이러한 접근 방식은 이미지에 대한 여러 수학적 기술로부터 파생된 색채 측정값과 구조적 특성(Structural Characteristics)을 모두 포함하는 더욱 풍부한 특징 텐서(Feature Tensor)를 생성한다.

예를 들어 산업용 표면 검사 시스템(Industrial Surface Inspection System)은 RGB 외관 정보, LAB 색채 차이, HSV 채도, YCbCr 루마로부터 계산된 기울기 응답(Gradient Response)을 결합할 수 있다. 이러한 표현은 시스템이 변색(Discoloration)을 긁힘(Scratch), 질감 불규칙성(Texture Irregularity), 밝기 변화(Brightness Variation)와 구분할 수 있도록 한다. 선택된 채널은 서로 다른 결함 범주(Defect Category)에서 예상되는 시각적 특성에 대한 도메인 지식(Domain Knowledge)을 반영한다.

특징 중복성(Feature Redundancy)은 다중 색상 공간 시스템에서 여전히 중요한 과제이다. 여러 채널이 밀접하게 관련된 밝기 또는 색채 특성을 설명할 수 있으며, 이로 인해 강한 통계적 상관관계(Statistical Correlation)가 발생할 수 있다. 상관관계 분석(Correlation Analysis), 상호 정보량 추정(Mutual Information Estimation), 특징 중요도 측정(Feature Importance Measurement)은 불필요한 성분을 식별하는 데 도움을 줄 수 있다. 주성분 분석(Principal Component Analysis, PCA)과 같은 차원 축소 기법(Dimensionality Reduction Method) 역시 관련된 변동 특성(Relevant Variation)을 유지하면서 더욱 간결한 표현을 생성할 수 있다.

고전적 머신러닝(Classical Machine Learning)에서 확장된 색상 표현은 픽셀 수준(Pixel-level), 영역 수준(Region-level), 이미지 수준(Image-level)의 특징 벡터(Feature Vector)로 변환될 수 있다. 통계적 집계 기법(Statistical Aggregation Method)은 평균(Mean), 분산(Variance), 히스토그램(Histogram), 기타 측정값을 통해 지역적 채널 분포(Local Channel Distribution)를 요약한다. 이러한 특징 벡터는 이후 서포트 벡터 머신(Support Vector Machine, SVM), 랜덤 포레스트(Random Forest), 기타 분류기(Classifier)를 통해 처리되어 분할, 재료 분류(Material Classification), 객체 인식(Object Recognition)을 수행할 수 있다.

합성곱 신경망(Convolutional Neural Network, CNN)에서 다중 색상 공간 표현은 확장된 입력 텐서(Expanded Input Tensor)의 형태로 직접 도입될 수 있다. 첫 번째 합성곱 계층(First Convolutional Layer)은 증가된 입력 채널(Input Channel)의 수를 수용해야 하며, 이를 통해 학습 가능한 커널(Trainable Kernel)이 서로 다른 색상 성분을 결합할 수 있다. 사전 학습된 RGB 아키텍처(Pretrained RGB Architecture)를 사용하는 경우 추가적인 입력 가중치(Input Weight)에 대한 적절한 초기화(Initialization)가 필요하며, 변경된 표현에 신경망을 적응시키기 위해 후속 미세 조정(Fine-tuning)이 필요하다.

대안적인 신경망 아키텍처(Alternative Neural Architecture)는 서로 다른 색상 공간을 독립적인 계산 분기(Computational Branch)를 통해 처리한 후 학습된 특징(Learned Feature)을 결합한다. 이러한 접근 방식은 개별 분기가 외관(Appearance), 색채 대비(Chromatic Contrast), 밝기 관련 구조에 특화될 수 있도록 한다. 특징 융합(Feature Fusion)은 서로 다른 신경망 깊이(Network Depth)에서 수행될 수 있으며, 직접적인 입력 연결(Input Concatenation)보다 높은 아키텍처 유연성(Architectural Flexibility)을 제공한다. 다만 추가적인 분기는 일반적으로 계산 복잡도(Computational Complexity)와 메모리 요구량(Memory Requirement)을 증가시킨다.

다중 색상 공간 표현의 효과(Effectiveness)는 통제된 절제 실험(Controlled Ablation Study)을 통해 평가되어야 한다. RGB만을 사용하는 기준 모델(RGB-only Baseline)은 RGB와 HSV, RGB와 LAB 또는 보다 많은 변환 채널의 조합을 사용하는 모델과 비교할 수 있다. 일관된 학습 조건(Training Condition), 평가 데이터셋(Evaluation Dataset), 모델 구성(Model Configuration)은 성능 향상(Performance Improvement)이 관련 없는 아키텍처 또는 최적화 방식의 차이가 아니라 선택된 색상 표현에서 비롯되는지를 판단하는 데 도움을 준다.

실시간(Real-time) 또는 엣지 컴퓨팅 환경(Edge Computing Environment)에 확장된 표현을 배포(Deployment)하는 경우 계산 효율성(Computational Efficiency)이 특히 중요하다. 추가적인 채널은 전처리 지연시간(Preprocessing Latency), 메모리 대역폭(Memory Bandwidth), 입력 차원성에 의존하는 연산의 계산 비용(Computational Cost)을 증가시킨다. 엔지니어는 특히 엄격한 지연시간(Latency), 전력 소비량(Power Consumption), 하드웨어 자원 제약(Hardware Resource Constraint) 아래에서 작동하는 경우 인식 정확도(Recognition Accuracy)의 향상이 이러한 추가적인 요구사항을 정당화하는지를 평가해야 한다.

환경 변화에 대한 강건성(Robustness to Environmental Variation) 역시 체계적으로 평가되어야 한다. 대안적인 색상 공간은 특정 밝기 변화에 대한 민감도(Sensitivity)를 감소시킬 수 있지만, 어떠한 색상 공간도 완전한 조명 불변성(Complete Illumination Invariance)을 보장하지는 않는다. 광원 스펙트럼(Light Source Spectrum), 카메라 노출(Camera Exposure), 화이트 밸런스(White Balance), 표면 반사(Surface Reflection)의 변화는 모든 파생 채널(Derived Channel)에 영향을 미칠 수 있다. 통제된 영상 획득(Controlled Acquisition), 대표성 있는 학습 데이터(Representative Training Data), 적절한 색상 증강(Color Augmentation)은 신뢰성 높은 다중 색상 공간 시스템의 중요한 구성 요소로 유지된다.

궁극적으로 다중 색상 공간 표현은 고전적 특징 공학이 추가적인 센서 측정값(Sensor Measurement)을 필요로 하지 않으면서 시각 정보에 대한 접근성(Accessibility)을 어떻게 향상시킬 수 있는지를 보여준다. 이러한 표현의 효과는 상호 보완적인 채널(Complementary Channel)의 선택, 공간적 일관성(Spatial Consistency)의 유지, 적절한 정규화의 적용, 중복성의 제어에 의존한다. 이러한 원리는 수작업 설계 색상 특징(Handcrafted Color Feature)을 경계 특징(Edge Feature), 질감 특징(Texture Feature), 통계적 특징(Statistical Feature), 학습된 합성곱 표현(Learned Convolutional Representation)과 통합하기 위한 기반을 확립한다.

## 02.06 Edge and Gradient Features [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

경계 및 기울기 특징(Edge and Gradient Feature)은 시각 정보(Visual Information)의 공간적 변화(Spatial Variation)를 설명하기 때문에 고전적 컴퓨터 비전(Classical Computer Vision)의 근본적인 구성 요소를 형성한다. 이러한 특징은 절대적인 픽셀 강도(Absolute Pixel Intensity)에만 집중하는 대신 인접한 이미지 위치 사이에서 발생하는 변화를 강조한다. 이러한 변화는 빈번하게 객체 경계(Object Boundary), 표면 불연속성(Surface Discontinuity), 구조적 패턴(Structural Pattern), 시각적으로 구별되는 영역 사이의 전이(Transition)에 대응한다.

경계(Edge)는 일반적으로 이미지 강도(Image Intensity) 또는 색채 정보(Chromatic Information)가 비교적 짧은 공간적 거리(Spatial Distance)에 걸쳐 크게 변화하는 위치로 이해할 수 있다. 경계는 물리적 객체 경계(Physical Object Boundary), 표면 반사율(Surface Reflectance)의 변화, 조명(Illumination)의 변화 또는 기하학적 불연속성(Geometric Discontinuity)에서 비롯될 수 있다. 따라서 경계 검출(Edge Detection)은 중요한 시각적 전이(Visual Transition)를 식별하지만, 반드시 그 근본적인 물리적 원인(Physical Cause)을 구별하는 것은 아니다.

이미지 기울기(Image Gradient)는 지역적 공간 변화(Local Spatial Change)에 대한 수학적 표현(Mathematical Representation)을 제공한다. 이차원 강도 이미지(Two-dimensional Intensity Image)의 경우 기울기는 수평 및 수직 좌표 방향(Horizontal and Vertical Coordinate Direction)을 따라 계산된 편미분(Partial Derivative)으로 구성된다. 이러한 미분값(Derivative)은 지역적 이웃 영역(Local Neighborhood) 내부에서 이미지 강도가 얼마나 빠르게 변화하는지를 설명하며, 시각적 전이의 강도(Strength)와 방향(Direction)에 대한 정보를 모두 제공한다.

디지털 이미지(Digital Image)는 연속 함수(Continuous Function)가 아닌 이산 픽셀 표본(Discrete Pixel Sample)으로 구성되므로 공간 미분(Spatial Derivative)은 일반적으로 수치 연산(Numerical Operation)을 통해 근사되어야 한다. 유한 차분법(Finite Difference Method)은 인접한 픽셀 값(Pixel Value)을 비교하여 강도 변화를 추정한다. 더욱 정교한 미분 연산자(Derivative Operator)는 여러 인접 픽셀을 통합하는 합성곱 커널(Convolution Kernel)을 사용하여 기울기 추정(Gradient Estimation)의 안정성(Stability)과 신뢰성(Reliability)을 향상시킨다.

수평 기울기(Horizontal Gradient)는 이미지의 수평축(Horizontal Axis)을 따른 강도 변화를 설명하는 반면, 수직 기울기(Vertical Gradient)는 수직축(Vertical Axis)을 따른 변화를 설명한다. 강한 수평 기울기는 빈번하게 수직 방향 경계(Vertically Oriented Boundary)에 대응하며, 강한 수직 기울기는 수평 방향 경계(Horizontally Oriented Boundary)에 대응한다. 이러한 관계는 기울기 방향(Gradient Direction)이 일반적으로 지역적 경계 방향(Local Edge Direction)에 수직(Perpendicular)이기 때문에 중요하다.

기울기 크기(Gradient Magnitude)는 수평 및 수직 미분 응답(Derivative Response)을 지역적 전이 강도(Local Transition Strength)에 대한 단일 측정값(Single Measurement)으로 결합한다. 이는 일반적으로 두 미분값의 제곱합(Sum of Squares)에 대한 제곱근(Square Root)을 계산하여 획득한다. 비교적 균일한 강도(Uniform Intensity)를 가진 영역은 작은 기울기 크기를 생성하는 반면, 급격한 전이(Sharp Transition)를 포함하는 영역은 더 큰 응답을 생성한다. 따라서 기울기 크기는 잠재적인 경계 위치(Potential Edge Location)에 대한 유용한 연속적 표현(Continuous Representation)을 제공한다.

기울기 방향(Gradient Orientation)은 이미지 강도가 가장 빠르게 증가하는 방향을 설명한다. 이는 일반적으로 수직 및 수평 기울기 성분(Gradient Component)에 두 인자 아크탄젠트 함수(Two-argument Arctangent Function)를 적용하여 계산한다. 방향 정보(Orientation Information)는 방향성 구조(Directional Structure), 윤곽선 구성(Contour Organization), 객체 기하학(Object Geometry), 질감 패턴(Texture Pattern)의 분석을 지원한다. 그러나 대응하는 기울기 크기가 0에 가까워지면 방향 추정값(Orientation Estimate)의 신뢰성이 감소한다.

이미지 기울기를 효율적으로 추정하기 위해 여러 고전적 연산자(Classical Operator)가 개발되었다. 로버츠 연산자(Roberts Operator)는 작은 대각선 차분 커널(Diagonal Difference Kernel)을 사용하는 반면, 프리윗 연산자(Prewitt Operator)는 더 넓은 이웃 영역을 통해 수평 및 수직 미분값을 추정한다. 소벨 연산자(Sobel Operator)는 가중치가 적용된 인접 픽셀(Weighted Neighboring Pixel)을 통합하여 미분 추정(Derivative Estimation)과 미분 방향에 수직인 방향에서의 제한적인 평활화(Limited Smoothing)를 결합한다.

샤르 연산자(Scharr Operator)는 특히 작은 합성곱 커널을 사용하는 경우 회전 정확도(Rotational Accuracy)를 향상시키도록 설계된 대안적인 기울기 추정 기법(Alternative Gradient Estimation Method)을 제공한다. 샤르 연산자의 가중 계수(Weighting Coefficient)는 소벨 연산자의 가중 계수와 다르며, 서로 다른 경계 방향(Edge Orientation)에 대해 더욱 일관된 미분 응답(Consistent Derivative Response)을 생성할 수 있다. 이러한 개선은 방향성 측정값(Directional Measurement)이 후속 기하학적 분석(Geometric Analysis) 또는 특징 추출(Feature Extraction)에 영향을 미치는 경우 유용하다.

이차 미분 연산자(Second-order Derivative Operator)는 공간적 강도 변화(Spatial Intensity Variation)를 식별하기 위한 또 다른 접근 방식을 제공한다. 라플라시안 연산자(Laplacian Operator)는 수평축과 수직축을 따른 이차 미분값(Second-order Derivative)을 하나의 스칼라 응답(Scalar Response)으로 결합한다. 적절한 평활화(Smoothing)와 경계 모델(Edge Model)이 적용된 조건에서 이러한 응답의 영교차점(Zero Crossing)은 경계 위치를 나타낼 수 있다. 그러나 이차 미분은 고주파 잡음(High-frequency Noise)에 특히 민감하므로 세심한 전처리(Preprocessing)가 필요하다.

미분 연산(Differentiation)은 센서 잡음(Sensor Noise)을 포함하는 고주파 변화(High-frequency Variation)를 증폭시키기 때문에 기울기 계산(Gradient Calculation) 이전에 이미지 평활화(Image Smoothing)가 빈번하게 수행된다. 가우시안 필터링(Gaussian Filtering)은 더 큰 구조적 전이(Structural Transition)를 보존하면서 작은 강도 변동(Intensity Fluctuation)을 감소시킨다. 선택된 평활화 스케일(Smoothing Scale)은 잡음 억제(Noise Suppression)와 공간적 세부 정보 보존(Spatial Detail Preservation) 사이의 균형을 결정하므로 실제 경계 검출 시스템(Practical Edge Detection System)에서 중요한 매개변수(Parameter)가 된다.

평활화와 미분 사이의 관계는 스케일 의존적 경계 분석(Scale-dependent Edge Analysis)을 위한 기반을 확립한다. 작은 평활화 커널(Smoothing Kernel)은 미세한 경계(Fine Boundary)를 보존하지만 잡음이 포함된 기울기 응답(Noisy Gradient Response)을 생성할 수 있다. 더 큰 커널은 중요하지 않은 변화를 억제하면서 더욱 넓은 구조를 강조하지만, 서로 가까이 위치한 경계(Closely Spaced Edge)를 흐리게 만들 수 있다. 따라서 다중 스케일 기울기 분석(Multi-scale Gradient Analysis)은 컴퓨터 비전 시스템이 서로 다른 공간 해상도(Spatial Resolution)에서 시각적 전이를 분석할 수 있도록 한다.

캐니 경계 검출기(Canny Edge Detector)는 비교적 얇고 연속적인 경계 표현(Continuous Edge Representation)을 생성하기 위해 여러 처리 단계(Processing Stage)를 통합한다. 일반적으로 가우시안 평활화(Gaussian Smoothing), 기울기 추정(Gradient Estimation), 비최대 억제(Non-maximum Suppression), 히스테리시스 임계값 처리(Hysteresis Thresholding)를 적용한다. 이러한 파이프라인(Pipeline)은 모든 강한 기울기 응답을 독립적인 경계로 취급하는 대신 지역적 방향 정보(Local Directional Information)와 연결성 관계(Connectivity Relationship)를 통합하여 검출된 경계의 일관성(Consistency)을 향상시킨다.

비최대 억제(Non-maximum Suppression)는 기울기 방향을 따라 지역적 최댓값(Local Maximum)을 유지함으로써 기울기 응답의 두께(Thickness)를 감소시킨다. 해당 방향을 따라 인접한 응답보다 작은 기울기 크기를 가진 픽셀은 억제된다. 이러한 연산은 넓은 기울기 영역(Broad Gradient Region)을 더욱 얇은 후보 경계(Candidate Boundary)로 변환하여 위치 결정 정확도(Localization Accuracy)를 향상시키고 동일한 시각적 전이와 관련된 중복 응답(Redundant Response)을 감소시킨다.

히스테리시스 임계값 처리(Hysteresis Thresholding)는 강한 응답(Strong Response)과 상대적으로 약한 후보(Weak Candidate)를 구분함으로써 경계 검출을 더욱 향상시킨다. 높은 임계값(High Threshold)을 초과하는 픽셀은 강한 경계(Strong Edge)로 인정되며, 중간 수준의 응답(Intermediate Response)은 강한 경계와 연결되어 있는 경우 유지된다. 이러한 메커니즘(Mechanism)은 잡음 또는 중요하지 않은 강도 변화에서 비롯될 수 있는 고립된 약한 응답(Isolated Weak Response)을 억제하면서 의미 있는 경계 연속성(Boundary Continuity)을 보존하는 데 도움을 준다.

경계 및 기울기 특징은 회색조 이미지(Grayscale Image)에만 제한되지 않는다. 유사한 회색조 강도(Grayscale Intensity)를 가지지만 색상이 상당히 다른 영역 사이에도 색채 경계(Chromatic Boundary)가 존재할 수 있다. 따라서 기울기 연산자(Gradient Operator)는 RGB, HSV, LAB, YCbCr 또는 반대색 채널(Opponent Color Channel)에 독립적으로 적용될 수 있다. 이러한 다중 채널 기울기 분석(Multi-channel Gradient Analysis)은 밝기 관련 전이(Brightness-related Transition)와 색채 전이(Chromatic Transition)에 대한 상호 보완적인 정보(Complementary Information)를 제공한다.

여러 색상 채널(Color Channel)에 걸쳐 기울기를 계산하는 경우 각각의 응답은 여러 수학적 전략(Mathematical Strategy)을 통해 결합될 수 있다. 단순한 접근 방식은 사용 가능한 채널 중 최대 기울기 크기(Maximum Gradient Magnitude)를 선택하는 것이며, 다른 기법은 미분 응답의 제곱값(Squared Derivative Response)을 집계하거나 결합 색상 기울기 텐서(Joint Color Gradient Tensor)를 구성한다. 선택된 전략은 색채 차이(Chromatic Difference)에 대한 민감도(Sensitivity), 채널 중복성(Channel Redundancy), 방향 일관성(Directional Consistency)에 영향을 미친다.

기울기 방향은 구조화된 수작업 설계 기술자(Structured Handcrafted Descriptor)를 위한 기반도 제공한다. 방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG)은 지역적 기울기 방향(Local Gradient Orientation)을 방향 히스토그램(Orientation Histogram)으로 집계하며, 일반적으로 기울기 크기에 따라 각각의 기여도(Contribution)에 가중치를 부여한다. HOG는 여러 공간 영역(Spatial Region)에 걸친 방향성 패턴(Directional Pattern)을 요약함으로써 개별 픽셀 값에 대한 의존성을 감소시키면서 특징적인 객체 형태(Characteristic Object Shape)와 구조적 배열(Structural Arrangement)을 포착한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 경계 및 기울기 특징은 치수 측정(Dimensional Measurement), 부품 정렬(Component Alignment), 표면 검사(Surface Inspection), 결함 검출(Defect Detection)을 지원한다. 긁힘(Scratch), 균열(Crack), 재료 경계(Material Boundary), 기하학적 불규칙성(Geometric Irregularity)은 빈번하게 특징적인 기울기 응답(Distinctive Gradient Response)을 생성한다. 그럼에도 불구하고 반사(Reflection), 그림자(Shadow), 조명 기울기(Illumination Gradient) 역시 유사한 패턴을 생성할 수 있으므로 신뢰성 높은 검사를 위해서는 통제된 영상 획득(Controlled Image Acquisition)과 상호 보완적인 특징 분석(Complementary Feature Analysis)이 중요하다.

로봇 인지 시스템(Robotic Perception System) 역시 환경 해석(Environmental Interpretation)을 위해 경계 및 기울기 정보를 활용한다. 구조적 경계(Structural Boundary)는 직선 검출(Line Detection), 기하학적 특징 추출(Geometric Feature Extraction), 이미지 대응 관계(Image Correspondence), 시각적 위치 추정(Visual Localization)을 지원할 수 있다. 기울기 기반 측정값(Gradient-based Measurement)은 계산 자원(Computational Resource)이 제한된 경우 특히 유용하지만, 그 효과는 이미지 품질(Image Quality), 환경 질감(Environmental Texture), 카메라 움직임(Camera Motion), 조명 조건(Illumination Condition)의 안정성에 의존한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)에서 초기 합성곱 계층(Early Convolutional Layer)의 학습된 필터(Learned Filter)는 빈번하게 고전적 경계 및 기울기 연산자와 유사한 응답을 나타낸다. 그러나 이러한 필터는 수동으로 정의되는 대신 학습(Training)을 통해 최적화된다. 수작업 설계 기울기 맵(Handcrafted Gradient Map) 역시 추가적인 입력 채널(Additional Input Channel)로 도입될 수 있으며, 이를 통해 신경망은 명시적인 구조 정보(Explicit Structural Information)와 학습된 시각 표현(Learned Visual Representation)을 결합할 수 있다.

경계 및 기울기 특징의 효과(Effectiveness)는 대상 응용 분야(Target Application)의 요구사항에 따라 평가되어야 한다. 관련 평가 기준(Evaluation Criteria)에는 경계 위치 결정 정확도(Boundary Localization Accuracy), 잡음 민감도(Noise Sensitivity), 방향 일관성(Directional Consistency), 계산 지연시간(Computational Latency), 환경 변화에 대한 강건성(Robustness to Environmental Variation)이 포함된다. 미분 연산자와 전처리 구성(Preprocessing Configuration) 사이의 비교는 단일 기법이 모든 상황에서 최적이라고 가정하지 않으면서 적절한 특징 추출 전략(Feature Extraction Strategy)을 식별하는 데 도움을 준다.

궁극적으로 경계 및 기울기 특징은 원시 이미지 측정값(Raw Image Measurement)과 상위 수준의 구조적 표현(Higher-level Structural Representation) 사이의 수학적 연결 관계(Mathematical Connection)를 확립한다. 이러한 특징은 지역적 공간 미분(Local Spatial Derivative)이 개별 픽셀 값에 명시적으로 부호화되어 있지 않은 경계, 방향성 패턴, 기하학적 관계(Geometric Relationship)를 어떻게 드러낼 수 있는지를 보여준다. 이러한 원리는 고급 경계 검출(Advanced Edge Detection), 방향 기반 기술자(Orientation-based Descriptor), 질감 분석(Texture Analysis), 현대 합성곱 특징 추출(Modern Convolutional Feature Extraction)을 위한 기반을 제공한다.

## 02.07 Sobel Scharr and Laplacian [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

소벨(Sobel), 샤르(Scharr), 라플라시안(Laplacian) 연산자는 디지털 이미지(Digital Image)에서 공간 미분 정보(Spatial Derivative Information)를 추출하기 위한 근본적인 수학적 도구(Mathematical Tool)이다. 이러한 연산자는 객체 경계(Object Boundary), 표면 불연속성(Surface Discontinuity), 구조적 패턴(Structural Pattern)과 관련된 지역적 강도 변화(Local Intensity Variation)를 강조한다. 세 가지 연산자 모두 고전적 컴퓨터 비전(Classical Computer Vision)에서 광범위하게 사용되지만, 미분 차수(Derivative Order), 방향적 특성(Directional Property), 잡음 민감도(Noise Sensitivity), 수학적 해석(Mathematical Interpretation)에서 차이를 나타낸다.

이러한 연산자의 이론적 기반(Theoretical Foundation)은 미분학(Differential Calculus)에서 비롯되며, 공간 미분(Spatial Derivative)은 연속적인 이미지 강도 함수(Continuous Image Intensity Function)의 변화를 설명한다. 일차 미분(First-order Derivative)은 특정 방향을 따른 강도 변화율(Rate of Intensity Change)을 측정하는 반면, 이차 미분(Second-order Derivative)은 이러한 변화율의 변화를 설명한다. 디지털 이미지는 이산 픽셀 표본(Discrete Pixel Sample)으로 구성되므로 이러한 미분값은 수치적 합성곱 연산(Numerical Convolution Operation)을 사용하여 근사되어야 한다.

소벨 연산자(Sobel Operator)는 두 개의 상호 보완적인 합성곱 커널(Complementary Convolution Kernel)을 통해 수평 및 수직 이미지 기울기(Horizontal and Vertical Image Gradient)를 추정하는 일차 미분 연산자(First-order Derivative Operator)이다. 각각의 커널은 일반적으로 3×3 픽셀의 공간적 크기(Spatial Size)를 가지며 양수, 음수, 0의 계수(Coefficient)를 포함한다. 이러한 계수는 하나의 좌표축(Coordinate Axis)을 따른 미분을 근사하는 동시에 수직 방향에서 제한적인 평활화(Limited Smoothing)를 수행하여 작은 강도 변동(Intensity Fluctuation)에 대한 민감도를 감소시킨다.

수평 소벨 커널(Horizontal Sobel Kernel)은 일반적으로 왼쪽 열에 음수 계수(Negative Coefficient)를 할당하고, 중앙 열에 0의 계수(Zero Coefficient)를 할당하며, 오른쪽 열에 양수 계수(Positive Coefficient)를 할당한다. 대응하는 계수의 크기(Coefficient Magnitude)는 1, 2, 1의 가중치 패턴(Weighting Pattern)을 따른다. 수직 커널(Vertical Kernel)은 수평 커널을 전치(Transpose)하여 획득하며, 이를 통해 동등한 수학적 구조(Mathematical Structure)를 사용하여 수직 좌표 방향(Vertical Coordinate Direction)을 따른 강도 변화를 추정할 수 있다.

소벨 연산자는 일차원 미분 커널(One-dimensional Derivative Kernel)과 일차원 평활화 커널(One-dimensional Smoothing Kernel)을 결합하는 분리 가능 필터링 연산(Separable Filtering Operation)으로도 해석할 수 있다. 미분 성분(Derivative Component)은 일반적으로 -1, 0, +1의 계수를 사용하며, 평활화 성분(Smoothing Component)은 1, 2, 1의 계수를 사용한다. 이러한 분리 가능성(Separability)은 두 개의 일차원 연산(One-dimensional Operation)으로 하나의 이차원 합성곱(Two-dimensional Convolution)을 대체할 수 있기 때문에 계산상의 이점(Computational Advantage)을 제공한다.

수평 및 수직 소벨 커널을 적용한 이후 생성된 기울기 성분(Gradient Component)은 기울기 크기(Gradient Magnitude)와 기울기 방향(Gradient Orientation)을 계산하기 위해 결합될 수 있다. 기울기 크기는 일반적으로 미분 응답(Derivative Response)의 제곱합(Sum of Squares)에 대한 제곱근(Square Root)으로부터 획득된다. 기울기 방향은 두 인자 아크탄젠트 함수(Two-argument Arctangent Function)를 사용하여 계산되며, 이미지 강도의 지역적 증가(Local Increase in Image Intensity)에 대한 방향 정보(Directional Information)를 제공한다.

소벨 연산자는 계산 효율성(Computational Efficiency), 방향성 분석(Directional Analysis), 제한적인 잡음 억제(Limited Noise Suppression) 사이의 실용적인 균형(Practical Balance)을 제공한다. 비교적 작은 커널은 실시간 이미지 처리(Real-time Image Processing), 임베디드 비전(Embedded Vision), 초기 구조적 특징 추출(Preliminary Structural Feature Extraction)에 적합하다. 그러나 이산적인 가중치 구조(Discrete Weighting Structure)는 방향성 근사 오차(Directional Approximation Error)를 발생시키므로, 동일한 강도를 가지지만 서로 다른 방향으로 배치된 경계가 약간 다른 응답을 생성할 수 있다.

샤르 연산자(Scharr Operator)는 특히 3×3 합성곱 커널을 사용하는 경우 이산 일차 미분 추정(Discrete First-order Derivative Estimation)의 회전 정확도(Rotational Accuracy)를 향상시키기 위해 개발되었다. 샤르 연산자는 소벨 연산자와 동일한 일반적인 수학적 원리(Mathematical Principle)를 따르지만 서로 다른 가중 계수(Weighting Coefficient)를 사용한다. 이러한 계수는 방향 의존적 오차(Orientation-dependent Error)를 감소시키고 서로 다른 공간 방향(Spatial Direction)에 걸쳐 더욱 일관된 기울기 추정값(Consistent Gradient Estimate)을 생성하도록 설계되었다.

일반적인 수평 샤르 커널(Horizontal Scharr Kernel)은 왼쪽 열에 -3, -10, -3의 음수 계수를 할당하고, 중앙 열에 0의 계수를 할당하며, 오른쪽 열에 대응하는 양수 계수를 할당한다. 수직 커널은 전치된 배열(Transposed Arrangement)을 사용한다. 소벨 연산자와 비교하면 샤르 연산자는 미분 커널(Derivative Kernel)의 중앙 행(Central Row) 또는 중앙 열(Central Column)에 상대적으로 더 높은 가중치를 부여한다.

샤르 연산자의 향상된 회전 특성(Improved Rotational Behavior)은 기울기 방향이 후속 특징 추출(Subsequent Feature Extraction)에 직접적으로 기여하는 경우 특히 유용하다. 방향 히스토그램(Orientation Histogram), 윤곽선 분석(Contour Analysis), 기하학적 측정(Geometric Measurement), 방향성 질감 특성화(Directional Texture Characterization)를 포함하는 응용 분야는 더욱 일관된 미분 추정값으로부터 이점을 얻을 수 있다. 그러나 향상된 회전 정확도가 모든 영상 획득 조건(Image Acquisition Condition)에서 반드시 우수한 잡음 억제 성능(Superior Noise Suppression)을 의미하는 것은 아니다.

소벨 연산자와 샤르 연산자의 수치적 응답(Numerical Response)은 커널 계수(Kernel Coefficient)의 크기가 서로 다르기 때문에 항상 직접적으로 비교할 수 있는 것은 아니다. 적절한 스케일링(Scaling) 없이 두 연산자를 동일한 이미지에 적용하면 상당히 다른 응답 범위(Response Range)가 생성될 수 있다. 의미 있는 비교(Meaningful Comparison)를 수행하기 위해서는 기울기 강도(Gradient Strength), 임계값 처리 특성(Thresholding Behavior), 후속 특징 품질(Downstream Feature Quality)을 평가하기 전에 미분 정규화(Derivative Normalization) 또는 일관된 응답 스케일링(Consistent Response Scaling)을 적용해야 한다.

라플라시안 연산자(Laplacian Operator)는 일차 공간 미분(First-order Spatial Derivative)이 아닌 이차 공간 미분(Second-order Spatial Derivative)을 추정하기 때문에 소벨 및 샤르 연산자와 근본적으로 다르다. 이차원 이미지(Two-dimensional Image)의 경우 라플라시안은 수평 및 수직 좌표축을 따른 이차 편미분(Second Partial Derivative)의 합으로 정의된다. 이러한 수학적 공식(Mathematical Formulation)은 방향성 기울기 벡터(Directional Gradient Vector)가 아닌 지역적 강도 곡률(Local Intensity Curvature)을 특성화하는 스칼라 응답(Scalar Response)을 생성한다.

여러 이산 합성곱 커널(Discrete Convolution Kernel)을 사용하여 라플라시안 연산자를 근사할 수 있다. 일반적인 4-이웃 공식(Four-neighbor Formulation)은 중앙 픽셀(Central Pixel)에 -4의 음수 계수를 할당하고 수평 및 수직 이웃 픽셀(Horizontal and Vertical Neighbor)에 +1의 양수 계수를 할당한다. 대안적인 8-이웃 공식(Eight-neighbor Formulation)은 대각선 이웃(Diagonal Neighbor)을 포함하며 중앙에 -8의 음수 계수를 할당한다. 반대 부호 규약(Opposite Sign Convention) 역시 일관되게 해석되는 경우 수학적으로 유효하다.

소벨 및 샤르 연산자와 달리 라플라시안 연산자는 기울기 방향을 직접적으로 제공하지 않는다. 대신 라플라시안 응답(Laplacian Response)은 지역적 강도 분포(Local Intensity Distribution)가 양의 곡률(Positive Curvature) 또는 음의 곡률(Negative Curvature)을 나타내는지를 설명한다. 연속적이고 적절하게 평활화된 이미지(Appropriately Smoothed Image)에서 이상적인 강도 전이(Idealized Intensity Transition)는 경계의 양쪽에 양수 및 음수의 이차 미분 응답(Second-derivative Response)을 생성할 수 있으며, 전이의 중심(Transition Center) 부근에서 영교차점(Zero Crossing)이 나타날 수 있다.

연속 라플라시안(Continuous Laplacian)은 수학적 정의가 좌표축의 방향에 의존하지 않기 때문에 회전 불변성(Rotational Invariance)을 가진다. 그러나 이산 라플라시안 커널(Discrete Laplacian Kernel)은 이러한 특성을 근사적으로만 구현하며, 방향적 특성(Directional Behavior)은 선택된 이웃 영역(Neighborhood)과 계수 배열(Coefficient Arrangement)에 따라 달라진다. 더 크거나 특수하게 설계된 커널은 회전 일관성(Rotational Consistency)을 향상시킬 수 있지만, 계산 요구량(Computational Requirement)을 증가시키고 공간적 위치 결정(Spatial Localization) 특성을 변화시킬 수 있다.

이차 미분(Second-order Differentiation)은 일반적으로 일차 미분(First-order Differentiation)보다 고주파 이미지 성분(High-frequency Image Component)을 더욱 강하게 증폭시킨다. 따라서 라플라시안 연산자는 센서 잡음(Sensor Noise), 압축 인공물(Compression Artifact), 미세한 강도 변동(Minor Intensity Fluctuation)에 특히 민감하다. 잡음이 포함된 이미지(Noisy Image)에 연산자를 직접 적용하면 수많은 불필요한 응답(Unwanted Response)이 생성될 수 있으므로, 사전 평활화(Preliminary Smoothing)는 실제 이차 미분 기반 경계 검출(Second-order Edge Detection)에서 중요한 고려 사항이 된다.

가우시안 라플라시안(Laplacian of Gaussian, LoG)은 이러한 잡음 민감도 문제를 해결하기 위해 가우시안 평활화(Gaussian Smoothing)와 라플라시안 미분(Laplacian Differentiation)을 결합한다. 가우시안 필터링(Gaussian Filtering)은 이차 미분값이 계산되기 전에 작은 스케일의 강도 변동(Small-scale Intensity Fluctuation)을 억제한다. 적절한 수학적 조건(Mathematical Condition)에서 합성곱(Convolution)과 미분(Differentiation)을 결합할 수 있기 때문에 전체 연산은 가우시안 함수(Gaussian Function)의 라플라시안으로부터 파생된 단일 필터(Single Filter)를 사용하여 구현할 수도 있다.

가우시안 평활화의 스케일 매개변수(Scale Parameter)는 가우시안 라플라시안에 의해 어떤 공간적 구조(Spatial Structure)가 강조되는지를 결정한다. 작은 스케일(Small Scale)은 미세한 세부 정보(Fine Detail)와 좁은 경계(Narrow Boundary)를 보존하는 반면, 큰 스케일(Large Scale)은 작은 변화를 억제하고 더욱 넓은 구조를 강조한다. 이러한 스케일 의존적 특성(Scale-dependent Behavior)은 다중 스케일 경계 검출(Multi-scale Edge Detection), 블롭 검출(Blob Detection), 서로 다른 공간 해상도(Spatial Resolution)에서 나타나는 이미지 구조(Image Structure)의 분석을 지원한다.

라플라시안 연산자는 원본 이미지(Original Image)와 적절하게 스케일링된 이차 미분 응답을 결합함으로써 이미지 선명화(Image Sharpening)에도 사용될 수 있다. 커널의 부호 규약(Kernel Sign Convention)에 따라 라플라시안 응답은 원래의 강도 값(Original Intensity Value)에 더해지거나 차감된다. 이러한 연산은 지역적 전이(Local Transition)를 강조하고 시각적으로 인지되는 선명도(Apparent Sharpness)를 증가시키지만, 과도한 선명화(Excessive Sharpening)는 잡음을 증폭시키고 바람직하지 않은 시각적 인공물(Visual Artifact)을 발생시킬 수 있다.

소벨, 샤르, 라플라시안 연산자의 실제 구현(Practical Implementation)에서는 수치 데이터 유형(Numerical Data Type)에 대한 세심한 관리가 필요하다. 미분 응답은 빈번하게 음수 값(Negative Value)을 포함하며 원본 이미지의 수치 범위(Numerical Range)를 초과할 수 있다. 부호 없는 8비트 표현(Unsigned Eight-bit Representation)에서 직접 계산을 수행하면 클리핑(Clipping) 또는 포화(Saturation)를 통해 중요한 정보가 손실될 수 있다. 따라서 미분 계산(Derivative Computation) 과정에서는 부호 있는 정수 표현(Signed Integer Representation) 또는 부동소수점 표현(Floating-point Representation)을 사용하는 것이 바람직하다.

경계 처리(Boundary Handling)는 합성곱 커널이 이미지의 범위를 벗어날 수 있는 인접 픽셀을 필요로 하기 때문에 또 다른 중요한 구현 고려 사항(Implementation Consideration)이 된다. 일반적인 패딩 전략(Padding Strategy)에는 제로 패딩(Zero Padding), 경계 복제(Replicated Boundary), 경계 반사(Reflected Boundary)가 포함된다. 서로 다른 전략은 이미지 테두리(Image Border) 부근에서 서로 다른 미분 응답을 생성할 수 있으며, 잠재적으로 인공적인 경계(Artificial Edge)를 발생시키거나 후속 구조적 측정(Structural Measurement)의 정확도에 영향을 미칠 수 있다.

이러한 미분 연산자(Derivative Operator)는 회색조 이미지(Grayscale Image)뿐만 아니라 대안적인 색상 공간(Alternative Color Space)의 개별 성분(Individual Component)에도 적용될 수 있다. 예를 들어 LAB 색채 채널(Chromatic Channel)에 소벨 또는 샤르 필터링을 적용하면 회색조 강도(Grayscale Intensity)만으로는 식별하기 어려운 색상 경계(Color Boundary)를 드러낼 수 있다. 선택된 색상 성분(Color Component)으로부터 계산된 라플라시안 응답 역시 국소적인 색채 불연속성(Localized Chromatic Discontinuity)과 미세한 표면 구조(Fine Surface Structure)를 강조할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 미분 연산자의 선택은 대상 검사 작업(Target Inspection Task)의 특성에 따라 달라진다. 소벨 필터링(Sobel Filtering)은 효율적인 경계 추출(Boundary Extraction)과 일반적인 구조 분석(Structural Analysis)에 적합하며, 샤르 필터링(Scharr Filtering)은 더욱 정확한 방향성 측정(Directional Measurement)이 요구되는 응용 분야를 지원할 수 있다. 라플라시안 필터링(Laplacian Filtering)은 적절한 잡음 억제 이후 미세 결함(Fine Defect), 국소적인 강도 곡률(Localized Intensity Curvature), 급격한 전이(Sharp Transition)를 강조하는 데 유용하다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)에서 소벨, 샤르, 라플라시안 커널은 합성곱을 통한 공간적 특징 추출(Spatial Feature Extraction)에 대한 해석 가능한 사례(Interpretable Example)를 제공한다. 초기 계층의 학습된 합성곱 필터(Learned Convolutional Filter)는 학습 과정에서 유사한 방향성 특성(Directional Characteristic) 또는 이차 미분 특성(Second-derivative Characteristic)을 형성할 수 있다. 고전적 미분 응답(Classical Derivative Response)은 추가적인 입력 채널(Additional Input Channel), 고정된 전처리 연산(Fixed Preprocessing Operation), 경계 인식 학습 목적함수(Edge-aware Learning Objective)의 구성 요소로 통합될 수도 있다.

궁극적으로 소벨, 샤르, 라플라시안 연산자는 디지털 이미지로부터 구조적 정보(Structural Information)를 추출하기 위한 상호 보완적인 접근 방식(Complementary Approach)을 보여준다. 소벨 연산자는 효율적인 일차 기울기 추정(First-order Gradient Estimation)을 제공하며, 샤르 연산자는 소형 미분 커널(Compact Derivative Kernel)에서 회전 정확도를 향상시키고, 라플라시안 연산자는 이차 강도 변화(Second-order Intensity Variation)를 강조한다. 이러한 연산자의 수학적 특성(Mathematical Property)과 구현 요구사항(Implementation Requirement)에 대한 이해는 고급 경계 검출(Advanced Edge Detection), 기울기 기반 기술자(Gradient-based Descriptor), 합성곱 특징 공학(Convolutional Feature Engineering)을 위한 기반을 확립한다.

## 02.08 Canny and Edge Pipelines [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

캐니 경계 검출기(Canny Edge Detector)는 일련의 유기적으로 연결된 처리 연산(Processing Operation)을 통해 의미 있는 이미지 경계(Image Boundary)를 식별하도록 설계된 고전적 컴퓨터 비전 알고리즘(Classical Computer Vision Algorithm)이다. 지역적 강도 변화(Local Intensity Variation)를 직접적으로 강조하는 단순한 미분 연산자(Derivative Operator)와 달리, 캐니는 잡음 억제(Noise Suppression), 기울기 추정(Gradient Estimation), 응답 세선화(Response Thinning), 연결성 분석(Connectivity Analysis)을 통합한다. 이러한 조합은 비교적 얇고 위치가 정확하며 연속적인 경계 표현(Continuous Edge Representation)을 생성한다.

1986년 존 캐니(John Canny)에 의해 소개된 이 알고리즘은 신뢰성 높은 경계 검출(Reliable Edge Detection), 정확한 경계 위치 결정(Accurate Edge Localization), 개별 경계에 대한 다중 응답 최소화(Minimal Multiple Response)라는 세 가지 주요 목표를 중심으로 개발되었다. 신뢰성 높은 검출은 잘못된 응답(False Response)을 억제하면서 중요한 경계를 식별하는 것을 요구한다. 정확한 위치 결정은 검출된 경계와 실제 경계 사이의 거리를 최소화하며, 응답의 유일성(Response Uniqueness)은 중복 검출(Redundant Detection)을 감소시킨다.

캐니 알고리즘(Canny Algorithm)은 공간 미분(Spatial Differentiation)이 고주파 잡음(High-frequency Noise)에 민감하기 때문에 이미지 전처리(Image Preprocessing)에서 시작된다. 무작위 강도 변동(Random Intensity Fluctuation)은 의미 있는 물리적 경계(Physical Boundary)가 존재하지 않는 경우에도 강한 미분 응답(Derivative Response)을 생성할 수 있다. 따라서 가우시안 평활화(Gaussian Smoothing)는 더욱 큰 공간적 스케일(Spatial Scale)에서 발생하는 구조적 전이(Structural Transition)를 보존하면서 중요하지 않은 변화를 억제하기 위해 기울기 추정 이전에 일반적으로 적용된다.

가우시안 평활화는 가우시안 분포(Gaussian Distribution)에서 파생된 계수(Coefficient)를 사용하여 인접한 픽셀 값(Neighboring Pixel Value)의 가중 결합(Weighted Combination)을 계산한다. 이러한 분포의 표준편차(Standard Deviation)는 유효 평활화 스케일(Effective Smoothing Scale)을 결정한다. 작은 표준편차는 미세한 이미지 세부 정보(Fine Image Detail)를 보존하지만 제한적인 잡음 억제를 제공하는 반면, 큰 표준편차는 잡음을 더욱 효과적으로 감소시키지만 좁거나 서로 가까이 위치한 경계(Closely Spaced Boundary)를 흐리게 만들 수 있다.

평활화 이후 수평 및 수직 이미지 미분값(Horizontal and Vertical Image Derivative)은 소벨(Sobel) 또는 가우시안 미분 필터(Derivative-of-Gaussian Filter)와 같은 연산자를 사용하여 추정된다. 이러한 미분 응답은 두 개의 좌표축(Coordinate Axis)을 따른 지역적 강도 변화를 설명한다. 두 응답의 결합은 후보 경계 위치(Candidate Edge Location)를 식별하고 이미지 강도(Image Intensity)가 가장 빠르게 변화하는 방향을 결정하기 위한 수학적 기반(Mathematical Foundation)을 제공한다.

기울기 크기(Gradient Magnitude)는 지역적 강도 전이(Local Intensity Transition)의 강도를 표현하기 위해 수평 및 수직 미분 성분(Derivative Component)으로부터 계산된다. 일반적인 공식(Formulation)은 두 성분의 제곱합(Sum of Squares)에 대한 제곱근(Square Root)을 사용하지만, 계산 효율적인 근사 기법(Computationally Efficient Approximation)도 사용될 수 있다. 더 큰 기울기 크기는 더욱 강한 후보 경계를 나타내지만, 해당 응답이 의미 있는 경계를 표현하는지를 독립적으로 결정하지는 않는다.

기울기 방향(Gradient Orientation)은 수직 및 수평 미분 성분에 두 인자 아크탄젠트 함수(Two-argument Arctangent Function)를 적용하여 획득된다. 이러한 방향은 강도가 최대로 증가하는 방향(Direction of Maximum Intensity Increase)을 식별하며, 일반적으로 지역적 경계 방향(Local Edge Direction)에 수직(Perpendicular)이다. 정확한 방향 추정(Accurate Orientation Estimation)은 후속 처리 단계(Subsequent Processing Stage)가 어떤 기울기 응답(Gradient Response)을 유지해야 하는지 결정하기 위해 방향 정보(Directional Information)를 사용하므로 특히 중요하다.

비최대 억제(Non-maximum Suppression, NMS)는 넓은 기울기 응답(Broad Gradient Response)을 더욱 얇은 후보 경계(Thin Candidate Boundary)로 변환하는 캐니 알고리즘의 핵심 구성 요소(Central Component)이다. 가우시안 평활화와 기울기 추정은 빈번하게 단일 강도 전이(Single Intensity Transition) 주변에 여러 인접 응답(Neighboring Response)을 생성한다. 비최대 억제는 대응하는 기울기 방향을 따라 지역적 최댓값(Local Maximum)을 나타내는 응답만을 유지함으로써 이러한 문제를 해결한다.

비최대 억제 과정에서 각각의 후보 픽셀(Candidate Pixel)은 추정된 기울기 방향을 따라 위치한 인접 기울기 크기(Neighboring Gradient Magnitude)와 비교된다. 해당 픽셀의 기울기 크기가 관련된 두 인접 응답 중 하나보다 작으면 해당 픽셀은 억제된다. 그렇지 않은 경우 잠재적 경계(Potential Edge)로 유지된다. 기울기 방향이 이산 픽셀 격자(Discrete Pixel Grid)와 정렬되지 않는 경우 인접 표본(Neighboring Sample) 사이의 보간(Interpolation)을 통해 이러한 비교의 정확도를 향상시킬 수 있다.

비최대 억제 이후 남아 있는 응답은 서로 다른 강도를 가진 후보 경계를 포함한다. 단일 임계값(Single Threshold)은 선택된 값에 따라 의미 있는 약한 경계(Meaningful Weak Boundary)를 제거하거나 과도한 잡음(Excessive Noise)을 유지할 수 있다. 캐니는 강한 경계(Strong Edge), 약한 경계 후보(Weak Edge Candidate), 중요하지 않은 응답(Insignificant Response)을 구별하기 위해 서로 다른 높은 임계값(High Threshold)과 낮은 임계값(Low Threshold)을 도입하는 이중 임계값 처리(Double Thresholding)를 통해 이러한 한계를 해결한다.

기울기 크기가 높은 임계값을 초과하는 픽셀은 강한 경계로 분류된다. 낮은 임계값보다 작은 픽셀은 제거되며, 두 임계값 사이에 위치한 응답은 약한 후보(Weak Candidate)로 분류된다. 이러한 중간 분류(Intermediate Classification)는 모든 중간 수준의 기울기 응답(Moderate Gradient Response)을 최종 표현(Final Representation)에서 유효한 경계(Valid Edge)로 즉시 인정하지 않으면서도 잠재적으로 의미 있는 경계 정보(Boundary Information)를 보존한다.

히스테리시스 임계값 처리(Hysteresis Thresholding)는 강한 경계와의 연결성(Connectivity)을 분석하여 어떤 약한 후보를 유지해야 하는지를 결정한다. 인접한 후보 픽셀을 통해 강한 경계와 연결된 약한 응답(Weak Response)은 인정되는 반면, 고립된 약한 응답(Isolated Weak Response)은 제거된다. 이러한 연결성 기반 메커니즘(Connectivity-based Mechanism)은 경계 연속성(Boundary Continuity)을 향상시키고 공간적으로 단절된 잡음(Spatially Disconnected Noise) 또는 미세한 강도 변동(Minor Intensity Fluctuation)과 관련된 오검출(False Detection)을 감소시킨다.

캐니 알고리즘의 최종 출력(Final Output)은 일반적으로 검출된 경계 픽셀(Detected Edge Pixel)이 배경 픽셀(Background Pixel)과 구별되는 이진 경계 맵(Binary Edge Map)이다. 이러한 표현은 연속적인 기울기 크기와 방향 정보(Continuous Gradient Magnitude and Orientation Information)를 제거하지만, 중요한 이미지 구조(Significant Image Structure)에 대한 간결한 기술(Compact Description)을 제공한다. 이러한 경계 맵은 후속 윤곽선 추출(Contour Extraction), 기하학적 분석(Geometric Analysis), 형태 인식(Shape Recognition), 공간적 측정(Spatial Measurement)에 특히 유용하다.

캐니 경계 검출의 효과(Effectiveness)는 선택된 평활화 스케일과 임계값(Threshold Value)에 상당 부분 의존한다. 고정 임계값(Fixed Threshold)은 통제된 영상 획득 조건(Controlled Acquisition Condition)에서 적절하게 작동할 수 있지만, 이미지 대비(Image Contrast) 또는 조명(Illumination)이 크게 변화하는 경우 신뢰성이 감소할 수 있다. 기울기 분포(Gradient Distribution), 통계적 측정값(Statistical Measurement), 응용 분야별 보정(Application-specific Calibration)을 기반으로 하는 적응형 임계값 선택(Adaptive Threshold Selection)은 서로 다른 특성을 가진 시각적 관측(Heterogeneous Visual Observation)에 걸쳐 일관성을 향상시킬 수 있다.

완전한 경계 처리 파이프라인(Complete Edge Processing Pipeline)은 빈번하게 캐니 검출기(Canny Detector)의 이전과 이후에 추가적인 연산(Additional Operation)을 포함한다. 초기 전처리(Initial Preprocessing)는 카메라 왜곡 보정(Camera Distortion Correction), 회색조 변환(Grayscale Conversion), 대비 정규화(Contrast Normalization), 관심 영역 추출(Region-of-Interest Extraction, ROI), 조명 보상(Illumination Compensation)을 포함할 수 있다. 이러한 연산은 입력 이미지(Input Image)의 품질과 일관성을 향상시키며, 관련 없는 환경적 변화(Irrelevant Environmental Variation)가 후속 경계 응답(Edge Response)을 지배할 가능성을 감소시킨다.

후처리 연산(Postprocessing Operation)은 검출된 경계 맵의 활용성(Usefulness)을 더욱 향상시킬 수 있다. 형태학적 닫힘 연산(Morphological Closing)은 작은 불연속성(Small Discontinuity)을 연결할 수 있으며, 연결 요소 분석(Connected-component Analysis)은 지정된 크기보다 작은 고립 구조(Isolated Structure)를 제거할 수 있다. 윤곽선 추적(Contour Tracing)은 연결된 경계 픽셀(Connected Edge Pixel)을 순서화된 경계 표현(Ordered Boundary Representation)으로 변환한다. 그러나 과도한 형태학적 처리(Excessive Morphological Processing)는 서로 다른 객체를 병합하거나 경계 기하학(Boundary Geometry)을 왜곡할 수 있으므로 세심한 매개변수 선택(Parameter Selection)이 필요하다.

경계 처리 파이프라인은 서로 다른 특징적 크기(Characteristic Size)를 가진 구조를 식별하기 위해 다중 공간 스케일(Multiple Spatial Scale)을 통합할 수도 있다. 미세 스케일 캐니 처리(Fine-scale Canny Processing)는 좁은 경계(Narrow Boundary)와 작은 결함(Small Defect)을 강조하는 반면, 거친 스케일 처리(Coarse-scale Processing)는 미세한 변화를 억제하고 더 큰 기하학적 구조(Geometric Structure)를 강조한다. 여러 스케일에 걸친 응답을 결합하면 구조적 포괄성(Structural Coverage)을 향상시킬 수 있지만, 중복 검출을 방지하기 위해 적절한 공간 정렬(Spatial Alignment)과 응답 융합(Response Fusion)이 필요하다.

캐니는 일반적으로 회색조 이미지(Grayscale Image)에 적용되지만, 색상 인식 경계 파이프라인(Color-aware Edge Pipeline)은 여러 색상 채널(Color Channel)로부터 상호 보완적인 경계 정보(Complementary Boundary Information)를 추출할 수 있다. LAB 색채 성분(Chromatic Component), HSV 채도(Saturation), 반대색 표현(Opponent Color Representation)은 회색조 강도(Grayscale Intensity)에서 명확하게 나타나지 않는 전이(Transition)를 드러낼 수 있다. 적절하게 정규화된 채널별 경계 응답(Channel-specific Edge Response)을 결합하면 유사한 밝기(Brightness)를 가지지만 서로 다른 색상을 가진 영역 사이의 경계 검출을 향상시킬 수 있다.

산업용 검사 시스템(Industrial Inspection System)에서 캐니 기반 파이프라인(Canny-based Pipeline)은 치수 측정(Dimensional Measurement), 부품 정렬(Component Alignment), 균열 검출(Crack Detection), 표면 품질 평가(Surface Quality Assessment)를 지원한다. 검출된 경계는 기하학적 특성(Geometric Property)을 추정하기 위해 직선 피팅(Line Fitting), 원 피팅(Circle Fitting), 윤곽선 기반 측정(Contour-based Measurement)을 사용하여 처리될 수 있다. 신뢰성 높은 물리적 측정(Physical Measurement)을 위해서는 추가적으로 카메라 보정(Camera Calibration), 통제된 조명(Controlled Illumination), 적절한 이미지 해상도(Image Resolution), 알려진 치수 기준(Dimensional Reference)에 대한 검증(Validation)이 필요하다.

로봇 인지 시스템(Robotic Perception System)은 직선 검출(Line Detection), 환경 구조 분석(Environmental Structure Analysis), 기하학적 특징 추출(Geometric Feature Extraction)을 위한 중간 표현(Intermediate Representation)으로 캐니 경계 맵을 사용할 수 있다. 허프 변환(Hough Transform)과 같은 기법과 결합되는 경우 경계 맵은 복도(Corridor), 구조적 경계(Structural Boundary), 기타 기하학적 랜드마크(Geometric Landmark)의 식별을 지원할 수 있다. 그럼에도 불구하고 이러한 경계 맵의 활용성은 환경 복잡도(Environmental Complexity), 모션 블러(Motion Blur), 조명 안정성(Illumination Stability)에 의존한다.

캐니 파이프라인의 계산 효율성(Computational Efficiency)은 이미지 해상도, 평활화 커널 크기(Smoothing Kernel Size), 미분 연산 구현(Derivative Implementation), 연결성 처리(Connectivity Processing)에 따라 달라진다. 분리 가능 가우시안 필터링(Separable Gaussian Filtering), 최적화된 합성곱 연산(Optimized Convolution Operation), 관심 영역 처리(Region-of-Interest Processing)는 계산 비용(Computational Cost)을 감소시킬 수 있다. 실시간(Real-time) 및 엣지 컴퓨팅(Edge Computing) 응용 분야에서는 전체 파이프라인을 처리 지연시간(Processing Latency), 메모리 소비량(Memory Consumption), 요구되는 검출 정확도(Detection Accuracy)에 따라 평가해야 한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 캐니 경계 맵을 추가적인 입력 채널(Additional Input Channel)로 통합하거나 보조 구조적 감독 신호(Auxiliary Structural Supervision Signal)를 구성하는 데 사용할 수 있다. 고전적 경계 정보(Classical Edge Information)는 학습 데이터(Training Data)가 제한되어 있거나 기하학적 경계(Geometric Boundary)가 특히 중요한 경우 유용한 귀납적 편향(Inductive Bias)을 제공할 수 있다. 그러나 고정된 경계 검출기(Fixed Edge Detector)는 잡음을 도입하고 관련 정보를 제거할 수도 있으므로 학습된 표현(Learned Representation)과의 통제된 비교(Controlled Comparison)가 필요하다.

궁극적으로 캐니 경계 검출(Canny Edge Detection)은 여러 상호 보완적인 이미지 처리 연산(Complementary Image-processing Operation)이 어떻게 일관된 구조적 특징 추출 파이프라인(Coherent Structural Feature Extraction Pipeline)으로 구성될 수 있는지를 보여준다. 가우시안 평활화는 잡음을 제어하고, 기울기 추정은 강도 전이를 식별하며, 비최대 억제는 위치 결정 정확도를 향상시키고, 히스테리시스(Hysteresis)는 의미 있는 연결성을 보존한다. 이러한 관계에 대한 이해는 고급 윤곽선 분석(Advanced Contour Analysis), 기하학적 비전(Geometric Vision), 고전적 기법과 학습 기반 기법을 결합한 하이브리드 인지 시스템(Hybrid Classical and Learned Perception System)을 위한 기반을 제공한다.

## 02.09 Gradient Magnitude and Orientation [w/Code]

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

기울기 크기(Gradient Magnitude)와 기울기 방향(Gradient Orientation)은 디지털 이미지(Digital Image)에서 발생하는 지역적 공간 변화(Local Spatial Variation)에 대한 근본적인 표현(Fundamental Representation)이다. 개별 픽셀 값(Pixel Value)이 특정 위치의 강도(Intensity) 또는 색상(Color)을 설명하는 반면, 이미지 기울기(Image Gradient)는 이러한 값이 인접한 영역(Neighboring Region)에 걸쳐 어떻게 변화하는지를 특성화한다. 기울기 크기는 지역적 전이(Local Transition)의 강도를 측정하며, 기울기 방향은 기반이 되는 이미지 강도가 최대로 증가하는 방향을 설명한다.

이미지 기울기의 수학적 기반(Mathematical Foundation)은 미분학(Differential Calculus)에서 비롯된다. 연속적인 이차원 이미지 강도 함수(Continuous Two-dimensional Image Intensity Function)의 경우 기울기는 수평 및 수직 좌표축(Horizontal and Vertical Coordinate Axis)을 따른 편미분(Partial Derivative)을 포함하는 벡터(Vector)로 정의된다. 이러한 미분값은 지역적 강도 변화율(Local Rate of Intensity Change)을 설명하며, 이를 통해 기울기 벡터(Gradient Vector)는 공간적 변화의 강도와 방향적 특성(Directional Characteristics)을 모두 표현할 수 있다.

디지털 이미지는 이산 픽셀 표본(Discrete Pixel Sample)으로 구성되므로 연속적인 공간 미분(Continuous Spatial Derivative)은 수치 연산(Numerical Operation)을 통해 근사되어야 한다. 유한 차분법(Finite Difference Method)은 인접한 픽셀 값을 비교하여 지역적 강도 변화를 추정하는 반면, 합성곱 기반 미분 연산자(Convolution-based Derivative Operator)는 더욱 넓은 공간적 이웃 영역(Spatial Neighborhood)을 통합한다. 소벨 연산자(Sobel Operator)와 샤르 연산자(Scharr Operator)는 수평 및 수직 기울기 성분(Horizontal and Vertical Gradient Component)을 효율적으로 획득하기 위해 일반적으로 사용된다.

기울기 크기는 일반적으로 수평 및 수직 미분 성분(Derivative Component)의 유클리드 노름(Euclidean Norm)으로 계산된다. 이러한 계산은 두 성분의 제곱합(Sum of Squares)에 대한 제곱근(Square Root)을 구하는 과정을 포함한다. 결과적으로 생성되는 음이 아닌 스칼라(Nonnegative Scalar)는 개별 미분값의 부호(Sign)와 독립적으로 지역적 강도 변화의 전체적인 강도를 나타낸다. 균일한 이미지 영역(Uniform Image Region)은 일반적으로 작은 기울기 크기를 생성하는 반면, 급격한 전이(Sharp Transition)는 더 큰 응답(Response)을 생성한다.

기울기 크기에 대한 대안적인 공식(Alternative Formulation)은 계산 요구량(Computational Requirement)을 감소시킬 수 있다. 일반적인 근사 기법(Approximation Method)은 수평 및 수직 미분 응답(Derivative Response)의 절댓값(Absolute Value)을 합산함으로써 곱셈(Multiplication)과 제곱근 연산(Square Root Operation)을 회피한다. 이러한 근사 방식은 계산 효율적(Computationally Efficient)이지만 유클리드 공식(Euclidean Formulation)보다 더 큰 방향 의존적 변화(Orientation-dependent Variation)를 발생시킨다. 따라서 이러한 방식의 적합성(Suitability)은 요구되는 정확도(Accuracy)와 사용 가능한 계산 자원(Computational Resource)에 의존한다.

기울기 방향은 일반적으로 수직 및 수평 기울기 성분에 두 인자 아크탄젠트 함수(Two-argument Arctangent Function)를 적용하여 계산된다. 두 성분의 비율(Ratio)에만 기반하는 일반적인 아크탄젠트 계산(Conventional Arctangent Calculation)과 달리, 이러한 함수는 사분면 정보(Quadrant Information)를 보존하고 수평 미분값(Horizontal Derivative)이 0인 경우도 처리할 수 있다. 결과적으로 생성되는 각도 값(Angular Value)은 선택된 이미지 좌표계(Image Coordinate System) 내부에서 지역적 강도가 최대로 증가하는 방향을 설명한다.

기울기 방향(Gradient Orientation)과 경계 방향(Edge Orientation) 사이에는 중요한 차이가 존재한다. 기울기 벡터는 일반적으로 지역적 경계(Local Edge)의 기하학적 방향(Geometric Direction)을 따르는 것이 아니라 해당 경계에 수직(Perpendicular)인 방향을 가리킨다. 예를 들어 어두운 영역과 밝은 영역 사이에 존재하는 수직 경계(Vertical Boundary)는 주로 수평 기울기(Horizontal Gradient)를 생성한다. 이러한 관계에 대한 이해는 윤곽선 분석(Contour Analysis), 기하학적 해석(Geometric Interpretation), 직선 검출(Line Detection), 방향성 특징 추출(Directional Feature Extraction)에 기울기 측정값을 사용하는 경우 필수적이다.

기울기 방향은 부호 있는 각도 규약(Signed Angular Convention) 또는 부호 없는 각도 규약(Unsigned Angular Convention)을 사용하여 표현할 수 있다. 부호 있는 방향(Signed Orientation)은 서로 반대되는 기울기 방향을 구별하며 일반적으로 전체 360도의 범위를 포함한다. 부호 없는 방향(Unsigned Orientation)은 180도 차이가 나는 방향을 동등하게 취급하여 0도부터 180도까지의 범위를 생성한다. 선택된 규약(Convention)은 해당 표현이 강도 전이의 극성(Polarity of Intensity Transition)을 보존할 것인지, 또는 기반이 되는 기하학적 정렬(Geometric Alignment)을 강조할 것인지를 결정한다.

기울기 방향의 신뢰성(Reliability)은 대응하는 기울기 크기에 크게 의존한다. 두 미분 성분이 모두 0에 가까워지면 작은 수치적 변동(Numerical Fluctuation) 또는 센서 잡음(Sensor Noise)이 추정된 각도(Estimated Angle)에 상당한 변화를 발생시킬 수 있다. 따라서 거의 균일한 영역(Nearly Uniform Region)에서 획득한 방향 측정값(Orientation Measurement)은 신중하게 취급되어야 한다. 크기 기반 마스킹(Magnitude-based Masking) 또는 가중치 부여(Weighting)는 후속 특징 추출 과정에서 신뢰성이 낮은 방향 정보(Unreliable Directional Information)의 영향을 감소시킬 수 있다.

기울기 계산(Gradient Calculation)은 미분 연산(Differentiation)이 급격한 공간적 변화(Rapid Spatial Variation)를 강조하기 때문에 고주파 잡음(High-frequency Noise)에 민감하다. 가우시안 평활화(Gaussian Smoothing)는 무작위 강도 변동(Random Intensity Fluctuation)을 억제하고 방향 일관성(Directional Consistency)을 향상시키기 위해 미분 추정(Derivative Estimation) 이전에 빈번하게 적용된다. 그러나 과도한 평활화(Excessive Smoothing)는 미세한 경계(Fine Boundary)를 약화시키고 경계 위치를 변화시킬 수 있다. 적절한 평활화 스케일(Smoothing Scale)은 이미지 해상도(Image Resolution), 잡음 특성(Noise Characteristics), 관련 구조의 공간적 크기(Spatial Dimension)에 의존한다.

기울기 추정의 회전 정확도(Rotational Accuracy)는 선택된 미분 연산자의 수학적 특성(Mathematical Property)에 영향을 받는다. 소벨 커널(Sobel Kernel)은 효율적인 일차 미분 근사(First-order Derivative Approximation)를 제공하는 반면, 샤르 커널(Scharr Kernel)은 작은 이웃 영역(Compact Neighborhood) 내부에서 회전 일관성(Rotational Consistency)을 향상시킨다. 커널 계수(Kernel Coefficient)와 정규화 계수(Normalization Factor)의 차이는 기울기 크기와 방향 모두에 영향을 미칠 수 있으므로 정량적 특징 비교(Quantitative Feature Comparison)를 위해서는 일관된 연산자 선택(Consistent Operator Selection)이 중요하다.

기울기 크기 맵(Gradient Magnitude Map)은 이미지 전체에 걸친 구조적 활동(Structural Activity)에 대한 연속적인 표현(Continuous Representation)을 제공한다. 시각화된 기울기 크기 맵(Visualized Magnitude Map)에서 밝은 영역(Bright Region)은 일반적으로 강한 강도 전이(Strong Intensity Transition)에 대응하는 반면, 어두운 영역(Dark Region)은 비교적 균일한 영역을 나타낸다. 이진 경계 맵(Binary Edge Map)과 달리 기울기 크기 표현(Gradient Magnitude Representation)은 응답 강도(Response Strength)의 차이를 보존하여 후속 알고리즘이 뚜렷한 경계(Prominent Boundary)와 상대적으로 약한 구조적 변화(Weak Structural Variation)를 구별할 수 있도록 한다.

기울기 방향 맵(Gradient Orientation Map)은 개별 이미지 위치에 각도 값을 할당함으로써 상호 보완적인 정보(Complementary Information)를 제공한다. 이러한 맵은 객체 윤곽선(Object Contour), 반복적 질감(Repetitive Texture), 기하학적 구조(Geometric Structure)와 관련된 지배적인 방향성 패턴(Dominant Directional Pattern)을 드러낼 수 있다. 방향은 순환 값(Circular Quantity)이기 때문에 일반적인 선형 평균화(Linear Averaging)는 각도 경계(Angular Boundary) 부근에서 잘못된 결과를 생성할 수 있다. 순환 통계 기법(Circular Statistical Method)은 방향 분포(Directional Distribution)를 요약하기 위한 더욱 적절한 도구를 제공한다.

방향 양자화(Orientation Quantization)는 연속적인 기울기 각도(Continuous Gradient Angle)를 이산적인 방향 범주(Discrete Directional Category)로 변환한다. 예를 들어 180도의 부호 없는 방향 범위(Unsigned Orientation Range)는 각각 20도를 포함하는 9개의 구간(Bin)으로 분할될 수 있다. 양자화(Quantization)는 표현 복잡도(Representational Complexity)를 감소시키고 히스토그램 기반 특징 추출(Histogram-based Feature Extraction)을 지원한다. 인접한 방향 구간(Adjacent Orientation Bin) 사이의 보간(Interpolation)은 구간 경계(Bin Boundary) 부근에서 발생하는 작은 변화로 인한 급격한 응답 변화를 감소시킬 수 있다.

기울기 크기와 방향은 함께 방향성 기울기 히스토그램 기술자(Histogram of Oriented Gradients Descriptor, HOG)를 위한 수학적 기반을 제공한다. 지역적 공간 셀(Local Spatial Cell) 내부에서 기울기 방향은 히스토그램(Histogram)으로 누적되며, 각각의 픽셀은 일반적으로 해당 기울기 크기에 따라 기여도(Contribution)를 제공한다. 이러한 가중치 부여 방식(Weighting Method)은 더욱 강한 구조적 전이(Structural Transition)를 강조하면서 약하고 잠재적으로 신뢰성이 낮은 방향 측정값(Directional Measurement)의 영향을 감소시킨다.

지역 정규화(Local Normalization)는 이미지 대비(Image Contrast)의 변화에 대한 기울기 기반 기술자(Gradient-based Descriptor)의 강건성(Robustness)을 더욱 향상시킨다. 인접한 공간 셀(Neighboring Spatial Cell)에서 계산된 히스토그램은 더 큰 블록(Block)으로 그룹화될 수 있으며, 결합된 응답 강도(Combined Response Strength)에 따라 정규화될 수 있다. 이러한 정규화(Normalization)는 특정한 곱셈적 강도 변화(Multiplicative Intensity Variation)에 대한 민감도(Sensitivity)를 감소시키지만, 조명 변화(Illumination Change), 반사(Reflection), 비선형 카메라 응답(Nonlinear Camera Response)에 대한 완전한 불변성(Complete Invariance)을 보장하지는 않는다.

기울기 분석(Gradient Analysis)은 여러 채널에 걸쳐 미분값을 독립적으로 계산함으로써 컬러 이미지(Color Image)로 확장될 수도 있다. RGB, LAB, YCbCr, 반대색 표현(Opponent Color Representation)은 색채 전이(Chromatic Transition)와 밝기 관련 전이(Brightness-related Transition)에 대한 상호 보완적인 정보를 제공한다. 다중 채널 기울기 전략(Multi-channel Gradient Strategy)은 가장 강한 채널 응답(Strongest Channel Response)을 선택하거나 여러 색상 성분(Color Component)의 방향 정보를 결합하는 통합 기울기 표현(Joint Gradient Representation)을 구성할 수 있다.

통합 색상 기울기 표현(Joint Color Gradient Representation)은 선택된 채널 전체의 수평 및 수직 미분값으로부터 파생된 지역 구조 텐서(Local Structure Tensor)를 사용하여 구성될 수 있다. 고윳값 분석(Eigenvalue Analysis)은 색상 변화의 지배적인 방향(Dominant Direction of Color Variation)을 식별하고 대응하는 강도를 추정한다. 이러한 접근 방식은 기울기 크기와 방향을 독립적으로 결합하는 방식에 대한 수학적으로 일관된 대안(Mathematically Consistent Alternative)을 제공하며, 특히 서로 다른 채널이 상이한 방향성 응답(Distinct Directional Response)을 나타내는 경우 유용하다.

다중 스케일 기울기 분석(Multi-scale Gradient Analysis)은 컴퓨터 비전 시스템(Computer Vision System)이 서로 다른 공간 해상도에서 나타나는 구조를 특성화할 수 있도록 한다. 미세 스케일 미분(Fine-scale Derivative)은 좁은 경계(Narrow Boundary)와 작은 질감 요소(Small Texture Element)를 강조하는 반면, 거친 스케일 미분(Coarse-scale Derivative)은 더욱 넓은 전이(Broad Transition)와 더 큰 기하학적 구조를 강조한다. 여러 스케일에 걸친 기울기 정보(Gradient Information)의 결합은 미분 정규화(Derivative Normalization)와 공간 정렬(Spatial Alignment)이 일관되게 처리되는 경우 구조적 표현(Structural Representation)을 향상시킬 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 기울기 크기와 방향은 표면 검사(Surface Inspection), 치수 측정(Dimensional Measurement), 부품 정렬(Component Alignment), 결함 특성화(Defect Characterization)를 지원한다. 크기 정보(Magnitude Information)는 긁힘(Scratch), 균열(Crack), 재료 불연속성(Material Discontinuity)을 식별하는 데 도움을 주며, 방향 정보는 이러한 특징의 방향적 구성(Directional Organization)을 설명한다. 이러한 측정값을 결합하면 길게 늘어난 결함(Elongated Defect)을 불규칙한 질감 변화(Irregular Texture Variation)와 구별할 수 있지만, 반사와 조명 기울기(Illumination Gradient) 역시 유사한 응답을 생성할 수 있다.

로봇 인지 시스템(Robotic Perception System) 역시 카메라 관측(Camera Observation)으로부터 구조적 정보(Structural Information)를 추출하는 과정에서 기울기 기반 표현(Gradient-based Representation)의 이점을 활용할 수 있다. 기울기 방향은 직선 검출, 이미지 대응 관계(Image Correspondence), 기하학적 특징 정합(Geometric Feature Matching)을 지원할 수 있으며, 기울기 크기는 추가적인 분석을 위한 정보량이 높은 영역(Informative Region)을 식별한다. 이러한 특징은 효율적이고 해석 가능한 시각 처리(Interpretable Visual Processing)가 요구되는 자원 제약 환경(Resource-constrained Environment)에서 특히 유용하다.

합성곱 신경망(Convolutional Neural Network, CNN)에서 기울기 크기와 방향은 추가적인 수작업 설계 입력 특징(Handcrafted Input Feature)으로 통합되거나 보조 구조적 학습 목적함수(Auxiliary Structural Learning Objective)를 구성하는 데 사용될 수 있다. 초기 합성곱 필터(Early Convolutional Filter)는 빈번하게 고전적 미분 연산자와 유사한 방향성 응답을 학습한다. 그럼에도 불구하고 학습된 표현(Learned Representation)은 작업별 특성(Task-specific Characteristic)에 적응할 수 있는 반면, 고정된 기울기 특징(Fixed Gradient Feature)은 관련 시각적 구조에 대해 사전에 정의된 수학적 가정(Predefined Mathematical Assumption)을 부여한다.

실제 구현(Practical Implementation)에서는 미분 정밀도(Derivative Precision), 수치 스케일링(Numerical Scaling), 각도 규약(Angular Convention), 이미지 좌표계에 대한 세심한 고려가 필요하다. 음수 응답(Negative Response)의 손실을 방지하기 위해 미분 계산 과정에서 부호 있는 표현(Signed Representation) 또는 부동소수점 표현(Floating-point Representation)이 유지되어야 한다. 방향 값(Orientation Value)은 라디안(Radian)과 도(Degree) 사이에서 일관되게 변환되어야 하며, 시각화(Visualization) 및 정규화 절차(Normalization Procedure)는 정량적 분석(Quantitative Analysis)에 사용되는 기반 측정값(Underlying Measurement)을 의도하지 않게 변경해서는 안 된다.

궁극적으로 기울기 크기와 방향은 공간적 강도 변화(Spatial Intensity Change)의 강도와 방향을 표현함으로써 지역적 이미지 구조(Local Image Structure)에 대한 상호 보완적인 기술(Complementary Description)을 제공한다. 이러한 두 가지 요소의 결합은 경계 검출(Edge Detection), 방향성 히스토그램(Directional Histogram), 질감 특성화(Texture Characterization), 기하학적 분석(Geometric Analysis), 합성곱 특징 공학(Convolutional Feature Engineering)을 위한 기반을 확립한다. 이러한 표현의 수학적 특성과 한계(Limitation)에 대한 이해는 고전적 기울기 정보(Classical Gradient Information)를 현대 컴퓨터 비전 시스템(Modern Computer Vision System)에 체계적으로 통합할 수 있도록 한다.

## 02.10 HOG Histogram of Oriented Gradients [w/Code]

![](images/image11.png){width="7.268055555555556in" height="7.268055555555556in"}

방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG)은 디지털 이미지(Digital Image)의 지역적 형태(Local Shape)와 구조적 특성(Structural Characteristic)을 표현하도록 설계된 수작업 특징 기술자(Handcrafted Feature Descriptor)이다. 개별 픽셀 강도(Pixel Intensity)에 직접적으로 의존하는 대신, HOG는 공간적으로 구성된 영역(Spatially Organized Region) 내부의 기울기 방향 분포(Gradient Orientation Distribution)를 설명한다. 이러한 접근 방식은 객체 경계(Object Boundary), 윤곽선(Contour), 방향성 패턴(Directional Pattern)에 대한 비교적 강건한 표현(Robust Representation)을 제공한다.

HOG 기술자(HOG Descriptor)는 2005년 나브니트 달랄(Navneet Dalal)과 빌 트릭스(Bill Triggs)의 연구를 통해 널리 알려졌으며, 특히 사람 검출(Human Detection) 분야에서 주목받았다. 이들의 연구는 지역적으로 정규화된 기울기 방향 히스토그램(Locally Normalized Gradient Orientation Histogram)이 복잡한 배경(Complex Background)으로부터 사람의 형상(Human Figure)을 효과적으로 구별할 수 있음을 입증하였다. 딥러닝(Deep Learning)이 광범위하게 도입되기 이전에 HOG는 객체 검출(Object Detection)과 시각 인식(Visual Recognition)을 위한 중요한 특징 추출 기법(Feature Extraction Technique)이 되었다.

HOG의 근본적인 원리(Fundamental Principle)는 객체의 외관(Appearance)과 형태(Shape)가 지역적 강도 기울기(Local Intensity Gradient)의 분포를 통해 특성화될 수 있다는 것이다. 객체 경계, 내부 구조(Internal Structure), 표면 패턴(Surface Pattern)은 시각적 기하학(Visual Geometry)을 집합적으로 설명하는 방향성 응답(Directional Response)을 생성한다. 이러한 응답을 지역 히스토그램(Local Histogram)으로 집계함으로써 HOG는 중요한 공간적 관계(Spatial Relationship)를 보존하면서 정확한 개별 픽셀 값에 대한 의존성을 감소시킨다.

HOG 특징 추출 파이프라인(HOG Feature Extraction Pipeline)은 일반적으로 이미지 전처리(Image Preprocessing)와 기울기 계산(Gradient Calculation)에서 시작되며, 이후 공간 셀 분할(Spatial Cell Partitioning), 방향 히스토그램 구성(Orientation Histogram Construction), 블록 정규화(Block Normalization), 특징 벡터 연결(Feature Vector Concatenation)이 수행된다. 각각의 연산은 원시 이미지 데이터(Raw Image Data)를 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)과 패턴 인식 시스템(Pattern Recognition System)에 적합한 구조화된 수치 표현(Structured Numerical Representation)으로 변환하는 데 기여한다.

이미지 전처리는 크기 조정(Resizing), 회색조 변환(Grayscale Conversion), 강도 정규화(Intensity Normalization), 감마 보정(Gamma Correction)을 포함할 수 있다. 크기 조정은 입력 표본(Input Sample) 전체에 걸쳐 일관된 공간적 크기(Consistent Spatial Dimension)를 확립하며, 강도 변환(Intensity Transformation)은 조명 차이(Illumination Difference)의 영향을 감소시킬 수 있다. HOG는 회색조 이미지(Grayscale Image) 또는 컬러 이미지(Color Image)에서 작동할 수 있지만, 선택된 전처리 전략(Preprocessing Strategy)은 모델 학습(Model Training), 검증(Validation), 배포(Deployment) 과정 전체에서 일관되게 유지되어야 한다.

기울기 계산은 HOG 기술자의 수학적 기반(Mathematical Foundation)을 확립한다. 수평 및 수직 미분값(Horizontal and Vertical Derivative)은 일반적으로 단순한 중심 유한 차분 필터(Centered Finite Difference Filter)를 사용하여 추정되지만, 대안적인 구현(Alternative Implementation)에서는 소벨 연산자(Sobel Operator)와 샤르 연산자(Scharr Operator)도 사용될 수 있다. 이러한 미분 응답(Derivative Response)은 좌표축(Coordinate Axis)을 따른 지역적 강도 변화를 설명하며, 기울기 크기(Gradient Magnitude)와 기울기 방향(Gradient Orientation)을 계산하는 데 필요한 정보를 제공한다.

기울기 크기는 지역적 강도 변화(Local Intensity Variation)의 강도를 나타내며, 일반적으로 수평 및 수직 미분 성분(Derivative Component)의 유클리드 노름(Euclidean Norm)을 사용하여 계산된다. 기울기 방향은 두 인자 아크탄젠트 함수(Two-argument Arctangent Function)를 사용하여 획득된다. 이러한 두 가지 값은 함께 구조적 전이(Structural Transition)의 강도와 방향을 설명하며, 중요한 경계(Significant Boundary)가 결과적인 특징 표현(Feature Representation)에 더욱 강하게 기여할 수 있도록 한다.

HOG는 일반적으로 0도부터 180도까지의 범위를 가지는 부호 없는 기울기 방향(Unsigned Gradient Orientation)을 사용한다. 이러한 규약(Convention)에서는 서로 반대 방향을 가리키는 기울기가 유사한 기하학적 정렬(Geometric Alignment)을 설명하기 때문에 동등하게 취급된다. 강도 전이의 극성(Polarity of Intensity Transition)이 대상 인식 작업(Target Recognition Task)에 중요한 정보를 포함하는 경우에는 전체 360도의 범위를 가지는 부호 있는 방향(Signed Orientation)도 사용될 수 있다.

입력 이미지(Input Image)는 셀(Cell)이라고 불리는 작은 공간적 영역(Small Spatial Region)으로 분할된다. 일반적인 HOG 구성(HOG Configuration)은 8×8 픽셀을 포함하는 셀을 사용하지만, 이미지 해상도(Image Resolution)와 객체 특성(Object Characteristic)에 따라 다른 크기가 선택될 수도 있다. 각각의 셀은 개별 기울기 측정값(Individual Gradient Measurement)이 방향성 구조(Directional Structure)에 대한 통계적 기술(Statistical Description)로 변환되는 지역적 집계 영역(Local Aggregation Region)의 역할을 수행한다.

각각의 셀 내부에서 기울기 방향은 사전에 정의된 개수의 히스토그램 구간(Histogram Bin)으로 양자화(Quantization)된다. 광범위하게 사용되는 구성은 부호 없는 방향 범위(Unsigned Orientation Range)를 9개의 구간으로 분할하며, 각각의 구간은 20도의 각도 간격(Angular Interval)에 대응한다. 모든 픽셀은 자신의 기울기 방향에 따라 히스토그램에 기여하며, 해당 기여도(Contribution)는 일반적으로 대응하는 기울기 크기에 의해 가중치가 부여된다.

크기 가중 투표(Magnitude-weighted Voting)는 강한 구조적 전이(Strong Structural Transition)가 약한 강도 변화(Weak Intensity Variation)보다 더욱 크게 기여하도록 보장한다. 예를 들어 뚜렷한 객체 경계(Prominent Object Boundary)를 따라 위치한 픽셀은 거의 균일한 영역(Nearly Uniform Region) 내부의 픽셀보다 더 큰 히스토그램 기여도(Histogram Contribution)를 생성한다. 이러한 가중치 부여 메커니즘(Weighting Mechanism)은 중요하지 않은 방향성 응답(Insignificant Directional Response)의 영향을 감소시키면서 의미 있는 기하학적 구조(Geometric Structure)의 표현을 향상시킨다.

방향 보간(Orientation Interpolation)은 각각의 기울기 기여도를 인접한 방향 구간(Neighboring Orientation Bin) 사이에 분배함으로써 히스토그램 안정성(Histogram Stability)을 향상시킬 수 있다. 공간 보간(Spatial Interpolation)은 추가적으로 인접한 셀(Adjacent Cell)에 걸쳐 기여도를 분배할 수 있다. 이러한 보간 메커니즘(Interpolation Mechanism)은 기울기 방향 또는 픽셀 위치(Pixel Position)의 작은 변화로 인해 발생하는 급격한 응답 변화를 감소시켜 결과적인 기술자가 미세한 공간적 변위(Minor Spatial Displacement)와 양자화 오차(Quantization Error)에 덜 민감하도록 한다.

개별 셀 히스토그램(Individual Cell Histogram)은 기울기 크기가 강도 스케일링(Intensity Scaling)에 따라 증가하거나 감소하기 때문에 지역적 이미지 대비(Local Image Contrast)의 차이에 여전히 민감하다. HOG는 인접한 셀을 블록(Block)이라고 불리는 더 큰 공간적 영역으로 그룹화(Grouping)함으로써 이러한 한계를 해결한다. 일반적인 블록은 2×2개의 셀을 포함하며, 8×8 픽셀 크기의 셀이 사용되는 경우 16×16 픽셀의 영역에 대응한다.

블록 정규화는 각각의 블록 내부에 포함된 셀의 결합된 응답 강도(Combined Response Strength)에 따라 히스토그램 값을 조정한다. 일반적인 정규화 기법(Normalization Method)에는 L1 정규화(L1 Normalization), L1 제곱근 정규화(L1-sqrt Normalization), L2 정규화(L2 Normalization), L2 히스테리시스 정규화(L2-Hys Normalization)가 포함된다. 이러한 기법은 지역적 대비 변화(Local Contrast Variation)에 대한 민감도를 감소시키고 서로 다른 영상 획득 조건(Image Acquisition Condition)에서 추출된 특징 표현의 일관성(Consistency)을 향상시킨다.

L2 정규화는 블록 특징 벡터(Block Feature Vector)를 해당 벡터의 유클리드 노름으로 나누며, 0으로 나누는 문제(Division by Zero)를 방지하기 위해 작은 수치적 안정화 상수(Numerical Stabilization Constant)를 포함한다. L2 히스테리시스 정규화는 일반적으로 0.2의 임계값(Threshold)에서 큰 정규화 특징 값(Normalized Feature Value)을 클리핑(Clipping)하고 이후 벡터를 다시 정규화함으로써 이러한 과정을 확장한다. 이러한 절차는 개별 블록 내부에서 예외적으로 강한 기울기 응답(Exceptionally Strong Gradient Response)이 지배적인 영향을 미치는 것을 제한한다.

HOG 블록은 공간적 포괄성(Spatial Coverage)과 정규화 일관성(Normalization Consistency)을 향상시키기 위해 빈번하게 인접한 블록(Neighboring Block)과 중첩(Overlap)된다. 예를 들어 2×2개의 셀로 구성된 블록은 하나의 셀에 해당하는 스트라이드(Stride)를 사용하여 이미지 전체를 이동할 수 있다. 결과적으로 개별 셀은 여러 중첩 블록(Overlapping Block)에 참여할 수 있으며, 이를 통해 해당 셀의 방향 히스토그램이 서로 다른 주변 영역(Surrounding Region)과 지역적 대비 조건(Local Contrast Condition)을 기준으로 정규화될 수 있다.

블록 정규화 이후 정규화된 히스토그램 값(Normalized Histogram Value)은 단일 특징 벡터(Single Feature Vector)로 연결된다. 이러한 값의 배열 순서(Ordering)는 입력 이미지 전체에 걸쳐 나타나는 방향성 패턴의 근사적인 공간적 배열(Approximate Spatial Arrangement)을 보존한다. 따라서 전역 방향 히스토그램(Global Orientation Histogram)과 달리 HOG는 특정 구조적 특성이 어느 위치에서 발생하는지에 대한 정보를 유지하며, 이를 통해 공간적으로 구성된 객체 형태(Spatially Organized Object Shape)를 인식하는 데 더욱 적합한 표현을 제공한다.

HOG 특징 벡터의 차원(Dimensionality)은 입력 이미지 크기(Input Image Dimension), 셀 크기(Cell Size), 블록 크기(Block Size), 블록 스트라이드(Block Stride), 방향 구간 개수(Number of Orientation Bins)에 따라 달라진다. 공간 해상도(Spatial Resolution)를 증가시키거나 셀 크기를 감소시키면 일반적으로 지역 히스토그램의 개수가 증가한다. 마찬가지로 방향 구간의 개수를 증가시키면 더욱 세밀한 방향 구별 능력(Directional Discrimination)을 제공하지만, 특징 차원(Feature Dimensionality)과 계산 요구량(Computational Requirement)도 증가한다.

일반적인 보행자 검출 구성(Pedestrian Detection Configuration)은 너비 64픽셀과 높이 128픽셀의 이미지 윈도우(Image Window)를 사용한다. 이러한 윈도우를 8×8 픽셀 크기의 셀로 분할하면 8×16개의 셀 격자(Cell Grid)가 생성된다. 하나의 셀에 해당하는 스트라이드를 가지는 2×2 셀 블록을 사용하면 수평 방향으로 7개, 수직 방향으로 15개의 블록 위치(Block Position)가 생성되며, 결과적으로 총 105개의 중첩 블록이 형성된다.

각각의 셀이 9개의 방향 구간을 포함하는 경우, 4개의 셀을 포함하는 하나의 블록은 36개의 히스토그램 값(Histogram Value)을 생성한다. 전체 105개 블록으로부터 정규화된 특징(Normalized Feature)을 연결하면 3,780개의 수치적 성분(Numerical Component)을 포함하는 기술자가 생성된다. 이러한 구성은 비교적 단순한 지역적 기울기 측정값(Local Gradient Measurement)이 객체의 공간적 구성(Spatial Organization)을 포착하는 고차원 표현(High-dimensional Representation)으로 어떻게 변환될 수 있는지를 보여준다.

추출된 HOG 특징 벡터(Extracted HOG Feature Vector)는 서포트 벡터 머신(Support Vector Machine, SVM), 로지스틱 회귀(Logistic Regression), 랜덤 포레스트(Random Forest), 다층 퍼셉트론(Multilayer Perceptron, MLP)과 같은 전통적인 지도학습 알고리즘(Conventional Supervised Learning Algorithm)에 입력될 수 있다. 선형 서포트 벡터 머신(Linear Support Vector Machine)은 레이블이 지정된 학습 표본(Labeled Training Example)으로부터 공간적으로 분포된 기울기 특징(Spatially Distributed Gradient Feature)의 판별적 조합(Discriminative Combination)을 효율적으로 학습할 수 있기 때문에 역사적으로 HOG 기반 객체 검출(HOG-based Object Detection)에서 특히 성공적으로 활용되었다.

고전적 객체 검출 파이프라인(Classical Object Detection Pipeline)에서 HOG 기술자는 빈번하게 슬라이딩 윈도우 탐색(Sliding-window Search)과 결합된다. 고정된 크기의 검출 윈도우(Fixed-size Detection Window)는 서로 다른 이미지 위치(Image Location)를 이동하며, 학습된 분류기(Trained Classifier)는 대응하는 특징 표현을 평가한다. 충분히 높은 분류 점수(Classification Score)를 생성하는 윈도우는 후보 객체 위치(Candidate Object Location)로 식별되며, 후속 처리(Subsequent Processing)는 중복되거나 서로 겹치는 검출 결과(Overlapping Detection)를 제거한다.

다중 스케일 객체 검출(Multi-scale Object Detection)은 서로 다른 해상도에서 이미지 표현(Image Representation)을 평가함으로써 슬라이딩 윈도우 접근 방식(Sliding-window Approach)을 확장한다. 이미지 피라미드(Image Pyramid)는 고정된 크기의 검출 윈도우가 서로 다른 겉보기 크기(Apparent Size)로 나타나는 객체를 식별할 수 있도록 한다. HOG 특징은 각각의 피라미드 계층(Pyramid Level)에서 계산되며, 검출된 위치(Detected Location)는 중첩된 예측 결과(Overlapping Prediction)를 통합하기 위한 비최대 억제(Non-maximum Suppression, NMS)가 적용되기 전에 원본 이미지 좌표(Original Image Coordinate)로 다시 매핑된다.

HOG는 작은 기하학적 변화(Small Geometric Variation)에 대해 부분적인 강건성(Partial Robustness)을 제공하지만, 임의의 회전(Arbitrary Rotation), 상당한 시점 변화(Substantial Viewpoint Change), 큰 스케일 차이(Large Scale Difference)에 대해 본질적으로 불변성(Invariance)을 가지지는 않는다. 객체를 회전시키면 기울기 방향 분포와 셀의 공간적 배열이 모두 변화한다. 회전 인식 전처리(Rotation-aware Preprocessing), 다중 스케일 분석(Multi-scale Analysis), 학습 데이터 증강(Training Data Augmentation)은 실제 인식 시스템(Practical Recognition System)에서 이러한 한계를 해결하는 데 도움을 줄 수 있다.

HOG는 여러 색상 채널(Color Channel)에 걸쳐 기울기를 계산함으로써 컬러 이미지로 확장될 수도 있다. 잘 확립된 하나의 접근 방식은 각각의 픽셀에서 가장 큰 기울기 크기(Largest Gradient Magnitude)를 생성하는 채널을 선택하고 해당 채널의 대응 방향(Corresponding Orientation)을 유지하는 것이다. 대안적인 구현 방식은 RGB, LAB 또는 기타 색상 성분(Color Component)으로부터 개별 기술자(Separate Descriptor)를 구성하고 이를 결합하여 상호 보완적인 구조적 정보(Structural Information)와 색채 정보(Chromatic Information)를 포착한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 HOG 기술자는 부품 인식(Component Recognition), 제품 분류(Product Classification), 방향 추정(Orientation Estimation), 표면 결함 검출(Surface Defect Detection)을 지원할 수 있다. 뚜렷한 기하학적 구조(Distinctive Geometric Structure)를 가진 객체는 빈번하게 지역적 기울기 방향의 특징적인 분포(Characteristic Distribution)를 생성한다. 통제된 조명(Controlled Illumination)과 일관된 카메라 위치 설정(Consistent Camera Positioning) 조건에서 HOG 기반 분류기(HOG-based Classifier)는 대규모 딥러닝 데이터셋(Large-scale Deep Learning Dataset)을 요구하지 않으면서 효율적이고 해석 가능한 솔루션(Interpretable Solution)을 제공할 수 있다.

로봇 인지 시스템(Robotic Perception System)은 보행자 인식(Pedestrian Recognition), 객체 식별(Object Identification), 환경 구조 분석(Environmental Structure Analysis)을 위해 HOG 특징을 활용할 수 있다. 결정론적 특징 추출 과정(Deterministic Feature Extraction Process)은 계산 특성(Computational Behavior)을 비교적 예측 가능하게 만들며, 이는 자원 제약형 임베디드 시스템(Resource-constrained Embedded System)에서 유용할 수 있다. 그러나 밀집 다중 스케일 검출(Dense Multi-scale Detection)은 고해상도 이미지(High-resolution Image)를 처리하거나 많은 수의 후보 위치(Candidate Location)를 탐색하는 경우 상당한 계산 비용(Computational Cost)을 발생시킬 수 있다.

실제 구현(Practical Implementation)은 OpenCV와 scikit-image와 같은 컴퓨터 비전 라이브러리(Computer Vision Library)를 통해 제공된다. 이러한 라이브러리는 셀 크기(Cell Dimension), 블록 크기(Block Dimension), 방향 구간, 정규화 기법 및 기타 특징 추출 설정(Feature Extraction Setting)에 대한 구성 가능한 매개변수(Configurable Parameter)를 제공한다. 기울기 계산, 보간(Interpolation), 정규화(Normalization), 특징 배열 순서(Feature Ordering)의 차이는 서로 다른 구현 방식으로 생성된 기술자가 수치적으로 상호 교환 가능(Numerically Interchangeable)하다고 자동적으로 가정해서는 안 된다는 것을 의미한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)에서 HOG는 지역적 미분 응답(Local Derivative Response), 공간적 집계(Spatial Aggregation), 정규화가 어떻게 판별적인 시각 표현(Discriminative Visual Representation)을 생성할 수 있는지에 대한 해석 가능한 사례(Interpretable Example)를 제공한다. 초기 합성곱 계층(Early Convolutional Layer)은 빈번하게 고전적 기울기 연산자(Classical Gradient Operator)와 유사한 방향성 필터(Directional Filter)를 학습하며, 더욱 깊은 계층(Deeper Layer)은 이러한 응답을 특정 인식 목적(Recognition Objective)에 적응된 점차 복잡한 표현(Complex Representation)으로 결합한다.

하이브리드 컴퓨터 비전 아키텍처(Hybrid Computer Vision Architecture)는 특징 연결(Feature Concatenation), 병렬 처리 분기(Parallel Processing Branch), 보조 분류 모델(Auxiliary Classification Model)을 통해 HOG 기술자와 학습된 CNN 특징(Learned CNN Feature)을 통합할 수 있다. 이러한 결합은 특히 학습 데이터셋(Training Dataset)이 제한된 경우 명시적인 기하학적 정보(Explicit Geometric Information)를 학습 기반 시스템(Learning-based System)에 도입할 수 있다. 이러한 접근 방식의 효과(Effectiveness)는 수작업 특징(Handcrafted Feature), 학습된 특징(Learned Feature), 결합된 특징 표현(Combined Feature Representation)을 비교하는 통제된 실험(Controlled Experiment)을 통해 확립되어야 한다.

궁극적으로 방향성 기울기 히스토그램(Histogram of Oriented Gradients)은 근본적인 기울기 측정값(Fundamental Gradient Measurement)이 어떻게 구조화되고 판별적인 시각 기술자(Structured and Discriminative Visual Descriptor)로 변환될 수 있는지를 보여준다. 방향 양자화(Orientation Quantization), 크기 가중 투표(Magnitude-weighted Voting), 공간적 구성(Spatial Organization), 중첩 블록(Overlapping Block), 지역 정규화(Local Normalization)의 결합은 고전적 특징 공학(Classical Feature Engineering)과 현대 합성곱 표현 학습(Modern Convolutional Representation Learning) 사이의 중요한 연결 관계를 확립한다.

## 02.11 Haar Features and Adaboost

![](images/image12.png){width="7.268055555555556in" height="7.268055555555556in"}

하르 유사 특징(Haar-like Feature)과 적응형 부스팅(Adaptive Boosting, AdaBoost)은 고전적 컴퓨터 비전(Classical Computer Vision)에서 수작업 특징 추출(Handcrafted Feature Extraction)과 지도 기계학습(Supervised Machine Learning)을 결합한 대표적인 기법이다. 하르 유사 특징은 인접한 직사각형 영역(Rectangular Region) 사이의 지역적 강도 관계(Local Intensity Relationship)를 설명하며, AdaBoost는 판별적 특징(Discriminative Feature)을 선택하고 결합하여 강한 분류기(Strong Classifier)를 구성한다. 이러한 두 가지 기법은 함께 시각 인식(Visual Recognition)과 객체 검출(Object Detection)을 위한 효율적인 프레임워크(Framework)를 확립한다.

하르 유사 특징과 AdaBoost의 결합은 2001년 폴 비올라(Paul Viola)와 마이클 존스(Michael Jones)의 연구를 통해 특히 주목받았다. 이들의 객체 검출 프레임워크(Object Detection Framework)는 직사각형 강도 특징(Rectangular Intensity Feature), 적분 이미지(Integral Image), 부스팅 분류기(Boosted Classifier), 계단식 아키텍처(Cascade Architecture)를 사용하여 정면 얼굴(Frontal Human Face)을 효율적으로 검출할 수 있음을 입증하였다. 이러한 접근 방식은 딥러닝(Deep Learning)이 광범위하게 도입되기 이전에 실시간 컴퓨터 비전(Real-time Computer Vision) 분야에서 중요한 발전을 이루었다.

하르 유사 특징의 수학적 영감(Mathematical Inspiration)은 인접한 영역 사이의 지역화된 차이(Localized Difference)를 통해 신호(Signal)를 표현하는 하르 웨이블릿(Haar Wavelet)에서 비롯된다. 객체 검출에 사용되는 직사각형 특징(Rectangular Feature)이 반드시 완전한 하르 웨이블릿 분해(Haar Wavelet Decomposition)와 동일한 것은 아니지만, 지역적 강도 대비(Local Intensity Contrast)를 측정한다는 유사한 원리를 사용한다. 이러한 측정값은 경계(Boundary), 직선(Line), 공간적으로 구성된 밝기 패턴(Spatially Organized Brightness Pattern)에 대한 정보를 제공한다.

하르 유사 특징은 일반적으로 양수 또는 음수 가중치(Positive or Negative Weight)가 할당된 두 개 이상의 인접한 직사각형 영역으로 구성된다. 특징 응답(Feature Response)은 각각의 영역 내부에 존재하는 픽셀 강도(Pixel Intensity)의 합계를 할당된 가중치에 따라 결합함으로써 계산된다. 큰 양수 또는 음수 응답(Positive or Negative Response)은 뚜렷한 강도 관계(Distinctive Intensity Relationship)를 나타내는 반면, 0에 가까운 응답은 비교적 균형 잡힌 강도 분포(Balanced Intensity Distribution)를 나타낸다.

두 직사각형 하르 유사 특징(Two-rectangle Haar-like Feature)은 인접한 직사각형 영역 사이의 강도 차이(Intensity Difference)를 측정한다. 수평으로 배열된 직사각형(Horizontally Arranged Rectangle)은 수직 강도 전이(Vertical Intensity Transition)에 응답하며, 수직으로 배열된 직사각형(Vertically Arranged Rectangle)은 수평 강도 전이(Horizontal Intensity Transition)에 응답한다. 이러한 구성(Configuration)은 방향성 경계(Directional Boundary)에 대한 계산적으로 단순한 표현(Computationally Simple Representation)을 제공하며, 고전적 미분 필터(Classical Derivative Filter)의 응답과 유사한 구조적 정보(Structural Information)를 포착할 수 있다.

세 직사각형 특징(Three-rectangle Feature)은 중앙 직사각형 영역(Central Rectangular Region)의 강도와 주변 영역(Surrounding Region)의 결합된 강도를 비교한다. 이러한 특징은 직선형 구조(Line-like Structure), 좁고 밝거나 어두운 영역(Narrow Bright or Dark Region), 반복적인 강도 배열(Repetitive Intensity Arrangement)을 식별하는 데 특히 유용하다. 네 직사각형 특징(Four-rectangle Feature)은 일반적으로 대각선으로 배열된 영역(Diagonally Arranged Region)에 교대로 가중치(Alternating Weight)를 적용하여 더욱 복잡한 공간적 대비 패턴(Spatial Contrast Pattern)을 포착한다.

하르 유사 특징은 고정된 검출 윈도우(Fixed Detection Window) 내부에서 서로 다른 공간적 위치(Spatial Location)와 스케일(Scale)에 따라 생성될 수 있다. 직사각형 크기(Rectangular Dimension)를 변경하면 기술자(Descriptor)가 서로 다른 크기의 구조에 응답할 수 있으며, 위치를 변경하면 공간적으로 지역화된 강도 관계(Spatially Localized Intensity Relationship)를 포착할 수 있다. 결과적으로 비교적 작은 검출 윈도우에서도 매우 많은 후보 직사각형 특징(Candidate Rectangular Feature)이 생성될 수 있다.

모든 직사각형 영역 내부의 픽셀 강도 합계(Sum of Pixel Intensities)를 직접 계산하면 상당한 계산 중복성(Computational Redundancy)이 발생한다. 비올라--존스 프레임워크(Viola--Jones Framework)는 누적 영역 테이블(Summed-area Table)이라고도 불리는 적분 이미지(Integral Image)를 통해 이러한 문제를 해결한다. 적분 이미지는 이미지의 왼쪽 상단 모서리(Upper-left Image Corner)부터 각각의 대응하는 공간적 위치까지 픽셀 강도의 누적합(Cumulative Sum)을 저장함으로써 효율적인 직사각형 영역 계산(Rectangular Region Calculation)을 가능하게 한다.

적분 이미지가 구성되면 임의의 축 정렬 직사각형 영역(Axis-aligned Rectangular Region) 내부의 강도 합계는 네 개의 누적값(Cumulative Value)과 소수의 산술 연산(Arithmetic Operation)을 사용하여 획득할 수 있다. 이러한 계산의 계산 비용(Computational Cost)은 직사각형 크기와 관계없이 일정하게 유지된다. 이러한 특성(Property)은 서로 다른 크기의 하르 유사 특징을 평가할 때 해당 특징을 구성하는 영역(Constituent Region) 내부의 모든 픽셀을 반복적으로 처리할 필요가 없도록 한다.

적분 이미지는 전체 이미지 픽셀 개수에 비례하는 선형 시간(Linear Time)으로 구성될 수 있다. 적분 이미지의 구성 과정은 수평 및 수직 방향(Horizontal and Vertical Direction)을 따른 누적 합산(Cumulative Summation)을 포함하며, 이를 통해 후속 직사각형 특징 평가(Rectangular Feature Evaluation)는 이전에 계산된 정보(Previously Calculated Information)를 재사용할 수 있다. 누적 강도 값(Cumulative Intensity Value)은 원본 픽셀 값(Original Pixel Value)보다 상당히 커질 수 있으므로 적절한 수치 데이터 유형(Numerical Data Type)을 선택해야 한다.

하르 유사 특징은 지역적 강도 관계를 효율적으로 설명하지만, 대부분의 후보 특징(Candidate Feature)이 특정 인식 작업(Recognition Task)에 대해 동일한 수준의 유용성(Usefulness)을 가지는 것은 아니다. 일부 특징은 뚜렷한 객체 구조(Distinctive Object Structure)에 강하게 응답할 수 있는 반면, 다른 특징은 관련 없는 배경 변화(Irrelevant Background Variation)를 포착할 수 있다. 따라서 추론(Inference) 과정에서 가능한 모든 특징을 평가하는 것은 불필요한 계산 비용(Unnecessary Computational Cost)을 발생시키고 잠재적으로 분류 신뢰성(Classification Reliability)을 감소시킬 수 있다.

AdaBoost는 정보량이 높은 특징(Informative Feature)을 선택하는 동시에 판별적 분류기(Discriminative Classifier)를 구성함으로써 이러한 문제를 해결한다. 이 알고리즘은 반복적 학습 과정(Iterative Training Process)을 통해 여러 약한 학습기(Weak Learner)를 더욱 강력한 예측 모델(Predictive Model)로 결합한다. 각각의 약한 학습기는 비교적 단순한 분류 규칙(Classification Rule)을 제공하며, 적절한 학습 조건(Training Condition)에서 이러한 학습기의 가중 결합(Weighted Combination)은 개별 학습기보다 상당히 우수한 분류 성능(Classification Performance)을 달성할 수 있다.

하르 기반 객체 검출(Haar-based Object Detection)에서 약한 분류기(Weak Classifier)는 일반적으로 학습된 결정 임계값(Learned Decision Threshold)과 극성(Polarity)을 사용하여 단일 직사각형 특징(Single Rectangular Feature)을 평가한다. 임계값(Threshold)은 양성 표본(Positive Sample)과 음성 표본(Negative Sample)을 구별하는 데 필요한 특징 응답의 기준을 결정하며, 극성은 임계값의 어느 쪽이 대상 클래스(Target Class)에 대응하는지를 지정한다. 이러한 분류기는 단순한 결정 구조(Simple Decision Structure)로 인해 빈번하게 결정 그루터기(Decision Stump)라고 불린다.

AdaBoost 학습 과정(AdaBoost Training Process)은 레이블이 지정된 양성 및 음성 이미지 표본(Labeled Positive and Negative Image Sample)의 집합에서 시작된다. 양성 표본은 대상 객체(Target Object)를 포함하는 반면, 음성 표본은 배경(Background) 또는 관련 없는 객체(Unrelated Object)를 나타낸다. 각각의 학습 표본(Training Sample)에는 초기 가중치(Initial Weight)가 할당되며, 이는 약한 분류기 선택(Weak Classifier Selection) 과정에서 해당 표본의 상대적 중요도(Relative Importance)를 결정한다. 이러한 가중치는 균일하게 초기화(Uniform Initialization)되거나 클래스 소속(Class Membership)에 따라 균형 있게 설정될 수 있다.

각각의 부스팅 반복(Boosting Iteration) 과정에서 후보 약한 분류기(Candidate Weak Classifier)는 가중 분류 오차(Weighted Classification Error)에 따라 평가된다. 가장 작은 가중 오차(Weighted Error)를 생성하는 분류기가 선택되며, 해당 분류기의 예측 신뢰성(Predictive Reliability)을 반영하는 계수(Coefficient)가 할당된다. 가중 오차가 더 낮은 분류기는 일반적으로 해당 성능이 부스팅 알고리즘(Boosting Algorithm)의 요구 조건을 충족하는 경우 결과적인 앙상블(Ensemble) 내부에서 더 큰 영향력(Influence)을 부여받는다.

약한 분류기가 선택된 이후에는 학습 표본의 가중치가 갱신(Weight Update)된다. 잘못 분류된 표본(Misclassified Sample)은 더 높은 상대적 중요도를 부여받는 반면, 올바르게 분류된 표본(Correctly Classified Sample)은 더 낮은 상대적 중요도를 부여받는다. 이러한 메커니즘(Mechanism)은 후속 약한 학습기(Subsequent Weak Learner)가 이전 분류기(Previous Classifier)가 분류하기 어려웠던 표본에 집중하도록 유도하며, 대상 객체와 구별하기 어려운 음성 패턴(Challenging Negative Pattern)을 구별하는 앙상블의 능력을 점진적으로 향상시킨다.

최종 강한 분류기(Final Strong Classifier)는 선택된 약한 분류기의 가중 예측값(Weighted Prediction)을 결합한다. 집계된 응답(Aggregated Response)에 결정 임계값을 적용하여 특정 이미지 영역(Image Region)이 대상 클래스에 속하는지를 결정한다. 원래의 후보 하르 유사 특징 중 일부 부분집합(Subset)만 유지되므로 AdaBoost는 통합된 학습 절차(Unified Learning Procedure) 내부에서 분류기 구성(Classifier Construction)과 특징 선택(Feature Selection)을 동시에 수행한다.

계단식 분류기 아키텍처(Cascade Classifier Architecture)는 여러 강한 분류기를 순차적 단계(Sequential Stage)로 구성함으로써 검출 효율성(Detection Efficiency)을 더욱 향상시킨다. 초기 단계(Early Stage)는 비교적 적은 수의 특징을 포함하며, 대부분의 양성 후보(Positive Candidate)를 보존하면서 명백한 음성 영역(Obvious Negative Region)을 신속하게 제거하도록 설계된다. 후반 단계(Later Stage)는 이전 분류 단계(Preceding Classification Stage)를 통과한 이미지 영역을 평가하기 위해 점차 높은 판별력을 가진 특징 조합(Discriminative Feature Combination)을 사용한다.

추론 과정에서 이미지 영역은 첫 번째 계단식 단계(First Cascade Stage)에 의해 평가된다. 해당 영역이 대응하는 분류 임계값(Classification Threshold)을 충족하지 못하면 후속 단계(Subsequent Stage)를 평가하지 않고 즉시 제거된다. 초기 단계에서 승인된 영역(Accepted Region)은 제거되거나 최종 검출 결과(Final Detection)로 승인될 때까지 추가적인 분류기(Additional Classifier)를 통과한다. 이러한 조기 제거 메커니즘(Early Rejection Mechanism)은 평균 계산 요구량(Average Computational Requirement)을 상당히 감소시킨다.

계단식 학습(Cascade Training)은 각각의 단계에서 검출률(Detection Rate)과 위양성률(False-positive Rate)에 대한 세심한 고려를 요구한다. 개별 단계(Individual Stage)는 일반적으로 높은 비율의 양성 표본을 보존하면서 상당한 비율의 음성 표본을 제거하도록 구성된다. 단계별 검출률(Stage-level Detection Rate)은 전체 계단식 구조에 걸쳐 곱해지므로 초기 단계에서 양성 표본을 과도하게 제거하면 전체 검출 성능(Overall Detection Performance)이 크게 감소할 수 있다.

어려운 음성 표본 채굴(Hard Negative Mining)은 실제 계단식 학습(Practical Cascade Training)의 중요한 구성 요소(Component)이다. 초기 분류기(Initial Classifier)가 구성된 이후에는 해당 분류기를 배경 이미지(Background Image)에 적용하여 대상 객체로 잘못 분류된 영역(Incorrectly Classified Region)을 식별한다. 이러한 분류하기 어려운 음성 표본(Challenging Negative Sample)은 이후 학습 과정에 통합되며, 후속 분류기가 더욱 판별적인 강도 관계(Discriminative Intensity Relationship)를 학습하고 반복적으로 발생하는 위양성 검출(False-positive Detection)을 감소시킬 수 있도록 한다.

하르 기반 객체 검출은 일반적으로 이미지 내부의 서로 다른 공간적 위치를 검사하기 위해 슬라이딩 윈도우 메커니즘(Sliding-window Mechanism)을 사용한다. 각각의 후보 윈도우(Candidate Window)는 학습된 계단식 분류기(Trained Cascade Classifier)를 사용하여 평가된다. 다중 스케일 검출(Multi-scale Detection)은 입력 이미지(Input Image)의 크기를 조정하거나 검출 윈도우와 특징 크기(Feature Dimension)를 변경함으로써 달성할 수 있다. 서로 중첩되는 양성 검출 결과(Overlapping Positive Detection)는 이후 그룹화(Grouping) 또는 비최대 억제(Non-maximum Suppression, NMS)를 통해 통합된다.

사람 얼굴 검출(Human Face Detection)은 하르 유사 특징의 실제적 중요성(Practical Significance)을 보여준다. 얼굴 영역(Facial Region)은 주변 볼 영역(Surrounding Cheek Region)보다 상대적으로 어두운 눈 영역(Eye Region)이나 인접 영역보다 밝은 콧등(Nasal Bridge)과 같이 인식 가능한 강도 관계(Recognizable Intensity Relationship)를 나타내는 경우가 많다. AdaBoost는 정면 얼굴과 배경을 구별하는 이러한 관계의 조합을 식별할 수 있지만, 해당 관계의 신뢰성(Reliability)은 조명(Illumination), 자세(Pose), 이미지 품질(Image Quality)에 의존한다.

하르 유사 특징과 AdaBoost는 대상 객체가 일관된 기하학적 특성(Geometric Characteristic)과 강도 특성(Intensity Characteristic)을 나타내는 경우 산업용 검사(Industrial Inspection), 부품 인식(Component Recognition), 임베디드 비전 응용 분야(Embedded Vision Application)를 지원할 수도 있다. 비교적 단순한 산술 연산과 선택적 특징 평가(Selective Feature Evaluation)는 계산 자원 제약 환경(Computationally Constrained Environment)에서 유리할 수 있다. 그러나 상당한 외관 변화(Substantial Appearance Variation)가 존재하는 경우 추가적인 전처리(Additional Preprocessing), 대표성 있는 학습 표본(Representative Training Sample), 대안적인 특징 표현(Alternative Feature Representation)이 필요할 수 있다.

방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG)과 비교할 때 하르 유사 특징은 지역적 기울기 방향 분포(Local Gradient Orientation Distribution)보다 직사각형 강도 관계(Rectangular Intensity Relationship)를 강조한다. HOG는 일반적으로 방향성 형태(Directional Shape)에 대한 더욱 풍부한 기술(Richer Description)을 제공하는 반면, 하르 유사 특징은 적분 이미지를 통한 효율적인 평가(Efficient Evaluation)를 제공한다. 두 기법의 상대적 효과(Relative Effectiveness)는 인식 작업, 객체 변동성(Object Variability), 사용 가능한 계산 자원(Computational Resource), 학습 데이터셋(Training Dataset)의 특성에 의존한다.

역사적 중요성(Historical Importance)에도 불구하고 하르 기반 부스팅 분류기(Haar-based Boosted Classifier)는 여러 가지 한계(Limitation)를 가진다. 고정된 직사각형 특징(Fixed Rectangular Feature)은 매우 복잡한 의미론적 구조(Semantic Structure)를 쉽게 표현할 수 없으며, 상당한 회전(Rotation), 가림(Occlusion), 조명 변화(Illumination Variation), 시점 변화(Viewpoint Change)가 발생하는 경우 검출 성능이 저하될 수 있다. 또한 AdaBoost는 학습 과정에서 어려운 표본(Difficult Example)에 점진적으로 더 높은 상대적 중요도를 부여하기 때문에 잘못된 레이블이 지정된 표본(Mislabeled Sample)과 이상치(Outlier)에 민감해질 수 있다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 계층적 특징 학습(Hierarchical Feature Learning)을 통해 이러한 한계의 상당 부분을 해결한다. 사전에 정의된 직사각형 패턴(Predefined Rectangular Pattern)의 집합에서 특징을 선택하는 대신, CNN은 학습 데이터(Training Data)로부터 합성곱 필터(Convolutional Filter)를 직접 학습한다. 그럼에도 불구하고 하르 유사 특징은 합성곱 표현 학습(Convolutional Representation Learning)에서 여전히 중요한 지역적 수용 영역(Local Receptive Field), 가중 공간 집계(Weighted Spatial Aggregation), 대비 민감 응답(Contrast-sensitive Response)의 근본적인 개념(Fundamental Concept)을 보여준다.

계단식 아키텍처는 현대의 효율적인 추론 시스템(Modern Efficient Inference System)과도 중요한 개념적 연결 관계(Conceptual Connection)를 제공한다. 조기 종료 신경망(Early-exit Network), 경량 선별 모델(Lightweight Screening Model), 다단계 검출 파이프라인(Multi-stage Detection Pipeline)은 유사하게 입력 복잡도(Input Complexity)에 따라 계산 자원을 할당하고자 한다. 이러한 시스템의 기반 표현(Underlying Representation)은 고전적 부스팅 분류기(Classical Boosted Classifier)와 다르지만, 더욱 높은 비용이 요구되는 처리를 수행하기 전에 정보량이 낮은 후보(Uninformative Candidate)를 제거한다는 공통된 원리(Common Principle)를 공유한다.

궁극적으로 하르 유사 특징과 AdaBoost는 수학적으로 단순한 이미지 측정값(Mathematically Simple Image Measurement)이 특징 선택(Feature Selection), 앙상블 학습(Ensemble Learning), 계산 최적화(Computational Optimization)를 통해 어떻게 효과적인 시각 인식 시스템(Visual Recognition System)으로 변환될 수 있는지를 보여준다. 이러한 기법을 적분 이미지 및 계단식 분류기와 통합함으로써 실시간 객체 검출(Real-time Object Detection)을 위한 역사적으로 중요한 프레임워크가 확립되었으며, 수작업 특징 기반 컴퓨터 비전(Handcrafted Computer Vision)에서 현대의 학습된 표현(Modern Learned Representation)으로 발전하는 과정을 이해하기 위한 기반(Foundation)을 제공한다.

## 02.12 LBP Local Binary Patterns [w/Code]

![](images/image13.png){width="7.268055555555556in" height="7.268055555555556in"}

지역 이진 패턴(Local Binary Patterns, LBP)은 디지털 이미지(Digital Image)의 지역적 질감 패턴(Local Texture Pattern)을 특성화하도록 설계된 고전적 수작업 특징 추출 기법(Classical Handcrafted Feature Extraction Technique)이다. 강도 전이(Intensity Transition)의 강도와 방향을 강조하는 기울기 기반 기술자(Gradient-based Descriptor)와 달리, LBP는 중심 픽셀(Central Pixel)과 주변 인접 픽셀(Surrounding Neighboring Pixel) 사이의 상대적 강도 관계(Relative Intensity Relationship)를 설명한다. 이러한 접근 방식은 지역적 이미지 구조(Local Image Structure)에 대한 계산적으로 효율적인 표현(Computationally Efficient Representation)을 제공한다.

지역 이진 패턴 기법(Local Binary Patterns Technique)은 1990년대 티모 오얄라(Timo Ojala), 마티 피에티카이넨(Matti Pietikäinen), 데이비드 하우드(David Harwood)에 의해 도입되었으며, 이후 질감 분류(Texture Classification)를 위한 더욱 일반적인 프레임워크(Framework)로 확장되었다. 이러한 기법의 발전은 비교적 단순한 이진 비교(Binary Comparison)가 의미 있는 구조적 정보(Structural Information)를 포착할 수 있음을 입증하였다. LBP는 질감 인식(Texture Recognition), 얼굴 분석(Facial Analysis), 산업용 검사(Industrial Inspection), 고전적 패턴 인식 시스템(Classical Pattern Recognition System)에서 광범위하게 사용되었다.

LBP의 근본적인 원리(Fundamental Principle)는 지역적 질감(Local Texture)이 절대 강도 값(Absolute Intensity Value)이 아닌 강도 차이(Intensity Difference)의 공간적 배열(Spatial Arrangement)을 통해 특성화될 수 있다는 것이다. 인접 픽셀은 선택된 중심 픽셀보다 밝거나 어두울 수 있으며, 이를 통해 뚜렷한 지역적 구성(Distinctive Local Configuration)이 생성된다. 이러한 관계를 이진 패턴(Binary Pattern)으로 인코딩(Encoding)하면 특정 조명 변화(Illumination Variation)에 대한 민감도(Sensitivity)를 감소시키면서 구조적 특성(Structural Characteristic)을 포착할 수 있다.

전통적인 LBP 연산자(Conventional LBP Operator)는 하나의 중심 픽셀과 8개의 주변 픽셀을 포함하는 3×3 픽셀 이웃 영역(Pixel Neighborhood)을 검사한다. 각각의 인접 픽셀 강도(Neighboring Pixel Intensity)는 중심 픽셀의 강도와 비교된다. 인접 픽셀 값이 중심 픽셀 값보다 크거나 같으면 비교 연산(Comparison Operation)은 1의 이진 값(Binary Value)을 생성한다. 그렇지 않은 경우에는 0의 이진 값을 생성하며, 결과적으로 8비트 표현(Eight-bit Representation)이 형성된다.

결과적으로 생성된 이진 값은 사전에 정의된 공간적 배열 순서(Predefined Spatial Ordering)에 따라 배치되며, 일반적으로 중심 픽셀을 기준으로 시계 방향(Clockwise Direction) 또는 반시계 방향(Counterclockwise Direction)을 따른다. 각각의 이진 위치(Binary Position)에는 대응하는 2의 거듭제곱(Power of Two)이 할당되며, 가중치가 적용된 값(Weighted Value)을 합산하여 정수 LBP 코드(Integer LBP Code)를 생성한다. 8개의 인접 픽셀을 사용하는 전통적인 연산자는 0부터 255까지 총 256개의 서로 다른 패턴(Distinct Pattern)을 생성할 수 있다.

이미지 전체에 LBP 연산자를 적용하면 각각의 유효 픽셀 위치(Valid Pixel Location)가 대응하는 정수 코드(Integer Code)로 표현되는 지역 이진 패턴 맵(Local Binary Pattern Map)이 생성된다. 이러한 맵은 원래의 밝기 값(Original Brightness Value)보다 지역적 강도 배열(Local Intensity Arrangement)을 강조한다. 서로 다른 코드는 주변 픽셀 구성(Surrounding Pixel Configuration)에 따라 평탄 영역(Flat Region), 경계(Boundary), 모서리(Corner), 고립된 강도 변화(Isolated Intensity Variation), 기타 기본적인 질감 구조(Elementary Texture Structure)에 대응할 수 있다.

LBP의 중요한 특성(Characteristic)은 엄격한 단조 증가 회색조 변환(Strictly Increasing Grayscale Transformation)에 대한 불변성(Invariance)이다. 변환(Transformation)이 픽셀 강도의 상대적 순서(Relative Ordering)를 보존하는 경우 인접 픽셀과 중심 픽셀 사이의 이진 비교 결과는 변경되지 않는다. 결과적으로 특정 밝기 조정(Brightness Adjustment)과 대비 변환(Contrast Transformation)은 생성된 LBP 코드를 변경하지 않는다. 그러나 잡음(Noise), 포화(Saturation), 공간적으로 변화하는 조명(Spatially Varying Illumination)은 이러한 특성을 저해할 수 있다.

전통적인 3×3 이웃 영역은 질감 분석(Texture Analysis)을 비교적 작은 공간적 스케일(Spatial Scale)로 제한한다. 일반화된 LBP 연산자(Generalized LBP Operator)는 구성 가능한 표본 추출 반경(Configurable Sampling Radius)과 인접 표본점 개수(Number of Neighboring Points)를 도입함으로써 이러한 한계를 해결한다. 바로 인접한 픽셀(Immediately Adjacent Pixel)에만 의존하는 대신, 중심 픽셀을 둘러싸는 원형 영역(Circular Region)의 원주를 따라 균등하게 분포된 각도 위치(Angular Position)에서 인접 강도 값을 표본 추출(Sampling)한다.

일반화된 LBP 연산자는 일반적으로 P와 R이라는 두 개의 매개변수(Parameter)를 사용하여 설명되며, P는 표본 추출점 개수(Number of Sampling Points)를 나타내고 R은 표본 추출 반경(Sampling Radius)을 나타낸다. 반경을 증가시키면 연산자가 더욱 넓은 질감 구조(Broader Texture Structure)를 포착할 수 있으며, 표본 추출점의 개수를 증가시키면 더욱 세밀한 각도 표본 추출(Finer Angular Sampling)이 가능해진다. 이러한 매개변수는 결과적인 질감 표현(Texture Representation)의 공간 해상도(Spatial Resolution)와 방향 해상도(Directional Resolution)를 결정한다.

원형 표본 추출 위치(Circular Sampling Position)는 항상 정수 픽셀 좌표(Integer Pixel Coordinate)와 정확하게 일치하지는 않는다. 이러한 경우 이중선형 보간(Bilinear Interpolation)과 같은 보간 기법(Interpolation Method)을 사용하여 주변 픽셀로부터 강도 값을 추정한다. 이러한 절차는 더욱 유연한 이웃 영역 구성(Flexible Neighborhood Configuration)을 가능하게 하며, 직사각형 픽셀 격자(Rectangular Pixel Grid)에 대한 의존성을 감소시킨다. 재현 가능한 특징 표현(Reproducible Feature Representation)을 획득하기 위해서는 일관된 보간(Consistent Interpolation)과 경계 처리(Boundary Handling)가 중요하다.

개별 LBP 코드는 지역적 구조를 설명하지만, 질감 인식은 일반적으로 더욱 넓은 이미지 영역(Image Region)에 걸친 통계적 집계(Statistical Aggregation)를 요구한다. LBP 히스토그램(LBP Histogram)은 선택된 영역 내부에서 서로 다른 이진 패턴의 발생 빈도(Frequency)를 기록한다. 각각의 히스토그램 구간(Histogram Bin)은 특정 LBP 코드 또는 패턴 범주(Pattern Category)에 대응하며, 지역적 질감 특성(Local Texture Characteristic)의 분포에 대한 압축된 통계적 표현(Compact Statistical Representation)을 제공한다.

히스토그램 정규화(Histogram Normalization)는 서로 다른 개수의 픽셀을 포함하는 영역에서 추출된 LBP 표현(LBP Representation)의 비교 가능성(Comparability)을 향상시킨다. 일반적인 접근 방식은 각각의 히스토그램 빈도수(Histogram Count)를 전체 유효 관측값 개수(Number of Valid Observations)로 나누어 상대 빈도 분포(Relative Frequency Distribution)를 생성하는 것이다. 정규화된 히스토그램(Normalized Histogram)은 이후 카이제곱 거리(Chi-square Distance), 히스토그램 교차(Histogram Intersection), 기타 통계적 유사도 함수(Statistical Similarity Function)와 같은 측정 기법을 사용하여 비교될 수 있다.

균일 지역 이진 패턴(Uniform Local Binary Patterns, Uniform LBP)은 기술자의 차원(Dimensionality)을 감소시키는 중요한 확장 기법(Extension)을 제공한다. 이진 패턴의 순환 수열(Circular Sequence) 내부에서 0과 1 사이의 전이(Transition)가 두 번 이하로 발생하는 경우 해당 패턴은 균일 패턴(Uniform Pattern)으로 간주된다. 연속적인 1 또는 0의 그룹(Continuous Group)을 포함하는 패턴은 경계와 반점(Spot)을 포함하는 기본적인 지역 구조(Elementary Local Structure)에 빈번하게 대응하므로 효율적인 질감 특성화(Texture Characterization)에 특히 유용하다.

8개의 인접 픽셀을 사용하는 LBP 연산자의 경우 가능한 256개의 이진 패턴 중 58개가 균일성 기준(Uniformity Criterion)을 충족한다. 전통적인 균일 LBP 히스토그램(Conventional Uniform LBP Histogram)은 이러한 58개의 패턴에 개별 구간(Individual Bin)을 할당하고, 나머지 모든 비균일 패턴(Non-uniform Pattern)을 하나의 추가 범주(Additional Category)로 통합한다. 결과적으로 생성되는 59차원 표현(59-dimensional Representation)은 정보량이 높은 다수의 지역적 질감 구성(Informative Local Texture Configuration)을 유지하면서 특징 차원(Feature Dimensionality)을 상당히 감소시킨다.

회전 불변성(Rotation Invariance)은 이미지를 회전시키면 인접 이진 값의 공간적 배열 순서가 변경될 수 있기 때문에 LBP 설계(LBP Design)에서 또 다른 중요한 고려 사항이다. 하나의 접근 방식은 LBP 코드에 대한 순환 비트 시프트(Circular Bitwise Shift)를 생성하고, 일반적으로 가장 작은 수치 값(Smallest Numerical Value)을 표준 표현(Canonical Representation)으로 선택하는 것이다. 이러한 절차는 이산적인 순환 이동(Discrete Circular Shift)에 의해서만 차이가 발생하는 패턴을 동일한 그룹으로 통합하지만, 보간과 이미지 표본 추출(Image Sampling)은 실제적인 회전 불변성을 제한할 수 있다.

회전 불변 균일 LBP(Rotation-invariant Uniform LBP)는 균일 패턴 분석(Uniform Pattern Analysis)과 회전 동등성(Rotational Equivalence)을 결합한다. 이러한 공식화(Formulation)에서는 균일 패턴이 이진 값 1의 개수(Number of Binary Ones)에 따라 표현되는 반면, 비균일 패턴은 공통 범주(Shared Category)에 할당된다. P개의 인접 표본점을 사용하는 경우 결과적인 히스토그램은 P+2개의 구간을 포함한다. 따라서 8개의 인접 표본점을 사용하는 구성은 압축된 10차원 질감 기술자(Compact Ten-dimensional Texture Descriptor)를 생성한다.

다중 스케일 LBP(Multi-scale LBP)는 여러 표본 추출 반경과 이웃 영역 구성(Neighborhood Configuration)을 사용하여 이진 패턴을 추출함으로써 질감 분석을 확장한다. 작은 반경(Smaller Radius)은 미세한 표면 변화(Fine Surface Variation)를 포착하는 반면, 큰 반경(Larger Radius)은 더욱 넓은 구조적 배열(Broader Structural Arrangement)을 설명한다. 서로 다른 스케일에서 획득한 정규화된 히스토그램을 결합하면 미세한 세부 구조(Microscopic Detail)와 더욱 큰 반복적 패턴(Larger Repetitive Pattern)을 모두 포함하는 질감에 대한 풍부한 표현(Richer Representation)을 제공할 수 있지만, 특징 차원과 계산 요구량(Computational Requirement)은 증가한다.

공간적으로 구성된 LBP 표현(Spatially Organized LBP Representation)은 전역 히스토그램 집계(Global Histogram Aggregation)를 통해 손실될 수 있는 정보를 보존할 수 있다. 이미지는 여러 지역적 영역(Local Region)으로 분할되며, 각각의 영역에 대해 개별 LBP 히스토그램(Separate LBP Histogram)이 계산된다. 이러한 히스토그램을 연결(Concatenation)하면 질감 분포(Texture Distribution)와 근사적인 공간적 배열(Approximate Spatial Arrangement)을 모두 설명하는 특징 벡터(Feature Vector)가 생성되며, 이는 얼굴 인식(Facial Recognition)과 구조화된 객체 분류(Structured Object Classification)에 유용하다.

기존 LBP 연산자(Original LBP Operator)는 인접 픽셀 값이 중심 픽셀 강도에 가까운 경우 작은 강도 변동(Small Intensity Fluctuation)에 민감할 수 있다. 미세한 센서 잡음(Minor Sensor Noise)은 이진 비교 결과를 반전시키고 서로 다른 코드를 생성할 수 있다. 지역 삼진 패턴(Local Ternary Patterns, LTP)은 중심 강도 주변에 허용 구간(Tolerance Interval)을 도입함으로써 이러한 한계를 해결하며, 인접 픽셀을 양성 범주(Positive Category), 중립 범주(Neutral Category), 음성 범주(Negative Category)로 분류할 수 있도록 한다.

추가적인 확장 기법(Additional Extension)은 전통적인 LBP가 명시적으로 보존하지 않는 상호 보완적 정보(Complementary Information)를 통합한다. 예를 들어 완성형 지역 이진 패턴(Completed Local Binary Patterns, CLBP)은 중심 픽셀에 대한 정보와 함께 지역적 강도 차이의 부호(Sign)와 크기(Magnitude)를 특성화한다. 이러한 표현은 상대적 강도 순서(Relative Intensity Ordering)만으로 충분하지 않은 경우 질감 판별 능력(Texture Discrimination)을 향상시킬 수 있지만, 추가적인 매개변수(Additional Parameter)와 특징 복잡도(Feature Complexity)를 도입한다.

LBP 기술자는 여러 색상 채널(Color Channel)에서 이진 패턴을 독립적으로 추출함으로써 컬러 이미지(Color Image)로 확장될 수 있다. RGB, LAB, HSV, 반대색 표현(Opponent Color Representation)은 밝기 변화(Brightness Variation)와 색채 변화(Chromatic Variation)에 관련된 상호 보완적인 질감 특성(Complementary Texture Characteristic)을 드러낼 수 있다. 채널별 히스토그램(Channel-specific Histogram)의 결합은 채널 선택(Channel Selection), 수치 표현(Numerical Representation), 특징 정규화(Feature Normalization)가 일관되게 처리되는 경우 인식 성능(Recognition Performance)을 향상시킬 수 있다.

방향성 기울기 히스토그램(Histogram of Oriented Gradients, HOG)과 비교할 때 LBP는 기울기 크기(Gradient Magnitude)와 방향 분포(Directional Distribution)보다 지역적 강도 순서(Local Intensity Ordering)를 강조한다. HOG는 객체 윤곽선(Object Contour)과 기하학적 형태(Geometric Shape)를 설명하는 데 특히 효과적인 반면, LBP는 지역적 질감 배열(Local Texture Arrangement)을 특성화하는 데 적합하다. 이러한 기술자를 결합하면 전통적인 기계학습(Conventional Machine Learning)과 하이브리드 컴퓨터 비전 시스템(Hybrid Computer Vision System)을 위한 상호 보완적인 구조적 정보(Complementary Structural Information)를 제공할 수 있다.

산업용 검사 시스템(Industrial Inspection System)에서 LBP는 표면 질감 분류(Surface Texture Classification), 재료 식별(Material Identification), 결함 인식(Defect Recognition)을 지원할 수 있다. 긁힘(Scratch), 부식(Corrosion), 오염(Contamination), 제조 불규칙성(Manufacturing Irregularity)은 정상 표면(Normal Surface)과 비교하여 지역 이진 패턴의 분포를 변화시킬 수 있다. 신뢰할 수 있는 검사(Reliable Inspection)를 위해서는 대표성 있는 기준 표본(Representative Reference Sample), 적절한 이웃 영역 스케일(Appropriate Neighborhood Scale), 통제된 영상 획득(Controlled Image Acquisition), 현실적인 환경 변화(Realistic Environmental Variation) 조건에서의 평가가 필요하다.

얼굴 인식과 생체인식 분석(Biometric Analysis)에서 공간적으로 구성된 LBP 히스토그램은 얼굴 구성 요소(Facial Component)와 피부 질감(Skin Texture)에 관련된 지역적 구조를 설명할 수 있다. 정렬된 얼굴 이미지(Aligned Facial Image)를 더욱 작은 영역으로 분할하면 이러한 특성의 공간적 배열을 보존하는 데 도움이 된다. 그럼에도 불구하고 상당한 자세 변화(Substantial Pose Change), 가림(Occlusion), 표정 변화(Expression Variation), 이미지 해상도(Image Resolution)의 차이는 전통적인 LBP 기반 인식 시스템(LBP-based Recognition System)의 신뢰성(Reliability)을 감소시킬 수 있다.

LBP의 계산 효율성(Computational Efficiency)은 강도 비교(Intensity Comparison), 이진 인코딩(Binary Encoding), 히스토그램 누적(Histogram Accumulation)에 기반한다는 특성에서 비롯된다. 전통적인 구현 방식(Conventional Implementation)은 비교적 적은 산술 처리(Arithmetic Processing)를 요구하며, 중앙처리장치(Central Processing Unit, CPU)와 임베디드 컴퓨팅 플랫폼(Embedded Computing Platform)에서 효율적으로 작동할 수 있다. scikit-image와 같은 라이브러리를 통해 제공되는 실제 구현(Practical Implementation)은 실험적 특징 추출(Experimental Feature Extraction)에 적합한 구성 가능한 표본 추출 매개변수(Configurable Sampling Parameter)와 패턴 인코딩 기법(Pattern Encoding Method)을 제공한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)에서 LBP는 추가적인 수작업 입력 표현(Handcrafted Input Representation)으로 통합되거나 학습된 특징 벡터(Learned Feature Vector)와 결합될 수 있다. 이진 질감 맵(Binary Texture Map)과 지역 히스토그램(Regional Histogram)은 학습된 합성곱 특징(Learned Convolutional Feature)을 보완할 수 있는 지역적 강도 관계에 대한 명시적 정보(Explicit Information)를 제공한다. 이러한 표현의 기여도(Contribution)는 특히 제한된 학습 데이터(Limited Training Data) 또는 뚜렷한 표면 질감(Distinctive Surface Texture)을 포함하는 응용 분야에서 통제된 비교 실험(Controlled Comparison)을 통해 평가되어야 한다.

궁극적으로 지역 이진 패턴(Local Binary Patterns)은 단순한 이웃 영역 비교(Simple Neighborhood Comparison)가 어떻게 복잡한 시각적 질감(Complex Visual Texture)에 대한 정보량이 높은 통계적 표현(Informative Statistical Representation)을 생성할 수 있는지를 보여준다. 이진 인코딩, 히스토그램 집계(Histogram Aggregation), 균일 패턴 선택(Uniform Pattern Selection), 회전 불변 매핑(Rotation-invariant Mapping), 다중 스케일 분석(Multi-scale Analysis)은 고전적 질감 인식(Classical Texture Recognition)을 위한 유연한 프레임워크(Flexible Framework)를 확립한다. 이러한 원리에 대한 이해는 후속 통계적 질감 기술자(Statistical Texture Descriptor)와 고전적 특징 및 학습된 특징을 결합하는 하이브리드 컴퓨터 비전 시스템(Hybrid Classical and Learned Computer Vision System)을 이해하기 위한 기반(Foundation)을 제공한다.

## 02.13 Haralick Texture Features

![](images/image14.png){width="7.268055555555556in" height="7.268055555555556in"}

하랄릭 질감 특징(Haralick Texture Features)은 디지털 이미지(Digital Image)에서 픽셀 강도(Pixel Intensity) 사이의 공간적 관계(Spatial Relationship)를 설명하기 위한 고전적 통계 접근 방식(Classical Statistical Approach)이다. 개별 강도 값을 독립적으로 분석하는 1차 통계 기술자(First-order Statistical Descriptor)와 달리, 하랄릭 특징은 정의된 공간적 이웃 영역(Spatial Neighborhood) 내부에서 강도 값의 쌍(Pair of Intensity Values)이 어떻게 발생하는지를 특성화한다. 이러한 접근 방식은 질감 규칙성(Texture Regularity), 대비(Contrast), 균일성(Uniformity), 구조적 복잡도(Structural Complexity)에 대한 정량적 정보(Quantitative Information)를 제공한다.

하랄릭 질감 분석(Haralick Texture Analysis)의 이론적 기반(Theoretical Foundation)은 1973년 로버트 M. 하랄릭(Robert M. Haralick), K. 샨무감(K. Shanmugam), 이츠하크 딘스타인(Its\'hak Dinstein)에 의해 확립되었다. 이들의 연구는 공간적 회색조 의존성 행렬(Spatial Gray-level Dependence Matrix)로부터 도출되는 체계적인 통계적 질감 기술자(Statistical Texture Descriptor)의 집합을 소개하였다. 이러한 기술자는 이후 원격 탐사(Remote Sensing), 의료 영상(Medical Imaging), 재료 분류(Material Classification), 산업용 검사(Industrial Inspection), 고전적 컴퓨터 비전(Classical Computer Vision)에서 중요한 도구가 되었다.

하랄릭 특징의 기반이 되는 근본적인 표현(Fundamental Representation)은 회색조 동시 발생 행렬(Gray-Level Co-occurrence Matrix, GLCM)이다. 이 행렬은 이미지 내부에서 지정된 공간적 변위(Spatial Displacement)에 따라 회색조 값의 쌍(Pair of Gray-level Values)이 얼마나 빈번하게 발생하는지를 기록한다. 고립된 강도 측정값(Isolated Intensity Measurement)이 아닌 인접 픽셀(Neighboring Pixel) 사이의 관계를 분석함으로써 GLCM은 지역적 질감 구조(Local Texture Structure)와 관련된 2차 통계적 특성(Second-order Statistical Property)을 포착한다.

GLCM의 구성(Construction)은 거리(Distance)와 방향(Direction)을 통해 공간적 변위를 정의하는 과정에서 시작된다. 일반적인 방향 구성(Directional Configuration)은 수평, 대각선, 수직 픽셀 관계(Horizontal, Diagonal, and Vertical Pixel Relationship)를 나타내는 0도, 45도, 90도, 135도를 포함한다. 선택된 거리는 쌍을 이루는 픽셀 사이의 공간적 간격(Spatial Separation)을 결정하며, 이를 통해 행렬은 서로 다른 스케일(Scale)과 방향(Orientation)에서 질감 구조를 특성화할 수 있다.

G개의 이산 회색조 수준(Discrete Gray Level)을 포함하는 이미지의 경우 대응하는 GLCM은 G개의 행(Row)과 G개의 열(Column)을 포함한다. 각각의 행렬 원소(Matrix Element)는 기준 픽셀(Reference Pixel)이 특정 회색조 값을 가지며, 공간적으로 변위된 인접 픽셀(Displaced Neighboring Pixel)이 다른 회색조 값을 가지는 발생 횟수(Number of Occurrences)를 기록한다. 모든 유효 픽셀 쌍(Valid Pixel Pair)에 대해 이러한 계수 연산(Counting Operation)을 반복하면 공간적 강도 관계(Spatial Intensity Relationship)에 대한 통계적 표현(Statistical Representation)이 생성된다.

회색조 양자화(Gray-level Quantization)는 계산 복잡도(Computational Complexity)를 감소시키고 통계적 신뢰성(Statistical Reliability)을 향상시키기 위해 동시 발생 행렬(Co-occurrence Matrix)을 구성하기 전에 빈번하게 적용된다. 8비트 회색조 이미지(Eight-bit Grayscale Image)는 256개의 가능한 강도 수준(Intensity Level)을 포함하며, 65,536개의 원소를 가진 행렬을 생성한다. 강도 표현(Intensity Representation)을 16개, 32개 또는 64개의 회색조 수준으로 감소시키면 더 작은 행렬이 생성되며, 일반적으로 개별 확률(Individual Probability)을 추정하는 데 사용할 수 있는 관측값(Observation)의 개수가 증가한다.

픽셀 쌍의 발생 횟수를 계산한 이후 GLCM은 일반적으로 각각의 행렬 원소를 기록된 전체 발생 횟수(Total Number of Recorded Occurrences)로 나누어 정규화(Normalization)된다. 결과적으로 생성된 정규화 행렬(Normalized Matrix)은 쌍을 이루는 회색조 값의 결합 확률 분포(Joint Probability Distribution)를 나타낸다. 이러한 정규화는 서로 다른 크기의 이미지 영역(Image Region)에서 추출된 질감 특징(Texture Feature)을 더욱 일관되게 비교할 수 있도록 하지만, 표본 추출 조건(Sampling Condition)의 차이는 여전히 해당 특징의 통계적 특성에 영향을 미칠 수 있다.

동시 발생 행렬은 방향성 표현(Directional Representation) 또는 대칭적 표현(Symmetric Representation)으로 구성될 수 있다. 방향성 행렬(Directional Matrix)은 기준 픽셀과 인접 픽셀의 순서(Ordering)를 보존하는 반면, 대칭 행렬(Symmetric Matrix)은 양쪽 변위 방향(Displacement Direction)과 관련된 발생 횟수를 결합한다. 대칭적 구성(Symmetric Construction)은 선택된 방향축(Orientation Axis)과 회색조 의존성(Gray-level Dependency)에 대한 정보를 유지하면서 공간적 관계의 역전(Reversal of Spatial Relationship)에 대한 민감도(Sensitivity)를 감소시킨다.

하랄릭 특징은 정규화된 동시 발생 행렬(Normalized Co-occurrence Matrix)에 수학적 함수(Mathematical Function)를 적용함으로써 계산된다. 기존 프레임워크(Original Framework)는 공간적 강도 분포(Spatial Intensity Distribution)의 서로 다른 특성을 설명하는 14개의 통계적 측정값(Statistical Measure)을 도입하였다. 이러한 측정값에는 각도 이차 모멘트(Angular Second Moment), 대비(Contrast), 상관관계(Correlation), 분산(Variance), 역차 모멘트(Inverse Difference Moment), 여러 합계 및 차이 통계량(Sum and Difference Statistics), 엔트로피(Entropy), 상관관계의 정보 측정값(Information Measures of Correlation), 최대 상관계수(Maximal Correlation Coefficient)가 포함된다.

각도 이차 모멘트(Angular Second Moment, ASM)는 정규화된 동시 발생 행렬 내부의 확률 값(Probability Value)을 제곱하여 합산함으로써 확률의 집중도(Probability Concentration)를 측정한다. 매우 반복적이거나 균일한 강도 관계(Repetitive or Uniform Intensity Relationship)를 포함하는 질감은 일반적으로 집중된 확률 분포(Concentrated Probability Distribution)와 비교적 큰 각도 이차 모멘트 값을 생성한다. 에너지(Energy)는 이와 밀접하게 관련된 기술자로서 일반적으로 각도 이차 모멘트의 제곱근(Square Root)으로 정의되지만, 구현 방식(Implementation)에 따라 용어의 사용에는 차이가 존재한다.

대비(Contrast)는 회색조 인덱스(Gray-level Index) 사이의 차이를 제곱한 값에 따라 동시 발생 확률(Co-occurrence Probability)에 가중치를 부여함으로써 공간적으로 관련된 픽셀 사이의 강도 차이(Intensity Difference)를 측정한다. 행렬의 주대각선(Main Diagonal)에서 멀리 떨어진 원소는 대비 측정값(Contrast Measurement)에 더욱 강하게 기여한다. 따라서 뚜렷한 강도 전이(Pronounced Intensity Transition), 불규칙한 표면 패턴(Irregular Surface Pattern), 강한 경계(Strong Boundary)를 포함하는 이미지는 비교적 높은 대비 값을 생성하는 경향이 있다.

상관관계(Correlation)는 쌍을 이루는 픽셀의 회색조 값 사이에 존재하는 통계적 의존성(Statistical Dependency)을 설명한다. 상관관계의 계산은 동시 발생 행렬로부터 도출된 주변 확률 분포(Marginal Probability Distribution)의 평균(Mean)과 표준편차(Standard Deviation)를 포함한다. 높은 양의 상관관계(Positive Correlation)는 인접한 강도 값이 함께 변화하는 경향을 나타내는 반면, 음의 상관관계(Negative Correlation)는 서로 반대되는 변화를 나타낸다. 균일 영역(Uniform Region)은 분산이 0에 가까워질 수 있으므로 특별한 처리(Special Handling)가 필요하다.

제곱합 분산 특징(Sum-of-squares Variance Feature)은 기댓값 강도(Expected Intensity)를 중심으로 회색조 값이 분산되는 정도(Dispersion)를 측정한다. 이러한 통계량은 동시 발생 행렬로부터 도출되지만, 대응하는 주변 강도 분포(Marginal Intensity Distribution)에 의해 결정된다. 따라서 쌍별 의존성(Pairwise Dependency)을 명시적으로 특성화하는 다른 하랄릭 특징을 보완하며, 분석 대상 영역(Analyzed Region) 내부의 회색조 수준에 대한 전반적인 변동성(Overall Variability) 정보를 제공한다.

역차 모멘트(Inverse Difference Moment, IDM)는 빈번하게 동질성(Homogeneity)이라고 불리며, 행렬의 주대각선 주변에 존재하는 동시 발생 확률의 집중도를 측정한다. 유사한 강도 값(Similar Intensity Value)을 포함하는 픽셀 쌍은 큰 강도 차이(Large Intensity Difference)를 포함하는 픽셀 쌍보다 더욱 강하게 기여한다. 부드럽거나 지역적으로 일관된 질감(Smooth or Locally Consistent Texture)은 일반적으로 높은 동질성 값을 생성하는 반면, 빈번하고 급격한 강도 전이(Abrupt Intensity Transition)를 포함하는 질감은 더 낮은 값을 생성하는 경향이 있다.

엔트로피(Entropy)는 동시 발생 확률 분포(Co-occurrence Probability Distribution)와 관련된 불확실성(Uncertainty) 또는 다양성(Diversity)을 측정한다. 엔트로피는 0이 아닌 각각의 확률(Nonzero Probability)에 해당 확률의 로그(Logarithm)를 곱한 값의 합에 음의 부호를 적용함으로써 계산된다. 높은 집중도를 가진 분포(Highly Concentrated Distribution)는 비교적 낮은 엔트로피를 생성하는 반면, 광범위하게 분산된 확률(Broadly Distributed Probability)은 더 높은 엔트로피를 생성한다. 이러한 특징은 이미지 질감의 통계적 복잡도(Statistical Complexity)와 불규칙성(Irregularity)에 대한 유용한 정보를 제공한다.

합계 평균(Sum Average), 합계 분산(Sum Variance), 합계 엔트로피(Sum Entropy)는 픽셀 쌍의 회색조 값의 합계에 따라 해당 픽셀 쌍을 그룹화(Grouping)하여 형성된 확률 분포(Probability Distribution)로부터 도출된다. 합계 평균은 결합된 강도의 기댓값(Expected Combined Intensity)을 설명하는 반면, 합계 분산과 합계 엔트로피는 해당 값의 분산 정도와 불확실성을 특성화한다. 이러한 특징은 공간적으로 구성된 질감(Spatially Organized Texture) 내부의 밝기 관계(Brightness Relationship)와 통계적 변동성(Statistical Variability)에 대한 상호 보완적인 정보(Complementary Information)를 제공한다.

차이 분산(Difference Variance)과 차이 엔트로피(Difference Entropy)는 쌍을 이루는 회색조 값 사이의 절대 차이(Absolute Difference)에 기반한 확률 분포로부터 도출된다. 차이 분산은 이러한 차이와 관련된 변동성을 특성화하는 반면, 차이 엔트로피는 해당 차이의 통계적 불확실성(Statistical Uncertainty)을 측정한다. 이러한 기술자는 일관된 지역적 강도 전이(Consistent Local Intensity Transition)가 지배적인 질감과 더욱 다양한 강도 관계(Intensity Relationship)를 포함하는 질감을 구별하는 데 도움을 준다.

상관관계의 정보 측정값(Information Measures of Correlation)은 정보 이론(Information Theory)으로부터 도출된 개념을 사용하여 쌍을 이루는 회색조 값 사이의 통계적 의존성을 평가한다. 이러한 측정값은 동시 발생 행렬의 결합 엔트로피(Joint Entropy)와 해당 행렬의 주변 분포(Marginal Distribution)로부터 계산된 수치적 측정값을 비교한다. 전통적인 선형 상관관계(Conventional Linear Correlation)와 달리 정보 기반 측정값(Information-based Measure)은 인접한 강도 값 사이에 존재하는 더욱 광범위한 형태의 통계적 의존성을 특성화할 수 있다.

최대 상관계수(Maximal Correlation Coefficient)는 결합 확률(Joint Probability)과 주변 확률(Marginal Probability)을 사용하여 구성된 보조 행렬(Auxiliary Matrix)의 고윳값(Eigenvalue)으로부터 도출되는 수학적으로 더욱 복잡한 하랄릭 기술자이다. 이러한 기술자는 쌍을 이루는 회색조 값 사이의 비선형 통계적 관계(Nonlinear Statistical Relationship)를 특성화한다. 해당 특징의 계산은 수치적 불안정성(Numerical Instability)과 추가적인 계산 요구량(Additional Computational Requirement)을 발생시킬 수 있으므로 단순화된 하랄릭 구현(Simplified Haralick Implementation)에서는 빈번하게 생략된다.

방향성 질감 분석(Directional Texture Analysis)은 여러 공간적 방향(Spatial Orientation)에 대해 개별 동시 발생 행렬과 하랄릭 특징을 계산하는 과정을 포함한다. 정렬된 섬유(Aligned Fiber), 방향성 긁힘(Directional Scratch), 반복적인 기하학적 패턴(Repetitive Geometric Pattern)을 포함하는 질감은 방향에 따라 상당히 다른 특징 값(Feature Value)을 생성할 수 있다. 방향별 기술자(Direction-specific Descriptor)를 보존하면 컴퓨터 비전 시스템(Computer Vision System)은 통계적 특성이 공간적 방향에 의존하는 비등방성 질감(Anisotropic Texture)을 특성화할 수 있다.

방향 독립적 질감 인식(Orientation-independent Texture Recognition)이 선호되는 경우 여러 방향에서 계산된 하랄릭 특징은 평균, 범위(Range), 표준편차를 사용하여 집계(Aggregation)될 수 있다. 이러한 집계는 평균적인 질감 특성(Average Texture Characteristic)에 대한 정보를 유지하면서 특정 방향 구성에 대한 민감도를 감소시킨다. 그러나 이산 표본 추출(Discrete Sampling)과 이미지 보간(Image Interpolation)이 기반 동시 발생 통계량(Underlying Co-occurrence Statistics)을 변화시킬 수 있으므로 방향 평균화(Directional Averaging)가 완전한 회전 불변성(Complete Rotation Invariance)을 보장하지는 않는다.

다중 스케일 하랄릭 분석(Multi-scale Haralick Analysis)은 여러 픽셀 변위 거리(Pixel Displacement Distance)에서 동시 발생 행렬을 구성함으로써 질감 특성화(Texture Characterization)를 확장한다. 작은 거리(Small Distance)는 바로 인접한 강도 관계(Immediate Intensity Relationship)와 미세한 질감 세부 구조(Fine Texture Detail)를 강조하는 반면, 더 큰 거리(Larger Distance)는 더욱 넓은 공간적 의존성(Broader Spatial Dependency)을 포착한다. 여러 거리에서 추출된 특징을 결합하면 서로 다른 공간적 스케일(Spatial Scale)의 구조를 포함하는 표면에 대한 더욱 풍부한 표현(Richer Representation)을 제공할 수 있다.

하랄릭 기술자는 전체 이미지에 걸쳐 전역적으로 계산(Global Calculation)되거나 더욱 작은 공간적 영역 내부에서 지역적으로 계산(Local Calculation)될 수 있다. 전역 특징 추출(Global Feature Extraction)은 전체적인 질감 특성(Overall Texture Characteristic)을 설명하는 압축된 특징 벡터(Compact Feature Vector)를 생성하는 반면, 지역 특징 추출(Local Feature Extraction)은 개별 구조 또는 결함(Defect)과 관련된 공간적 변화(Spatial Variation)를 보존한다. 슬라이딩 윈도우 분석(Sliding-window Analysis)은 추가적으로 대비, 엔트로피, 동질성 및 기타 질감 측정값(Texture Measurement)이 이미지 전체에서 어떻게 변화하는지를 나타내는 공간적 특징 맵(Spatial Feature Map)을 생성할 수 있다.

지역 분석 윈도우(Local Analysis Window)의 크기는 공간적 위치 특정 능력(Spatial Localization)과 통계적 신뢰성 모두에 영향을 미친다. 작은 윈도우(Small Window)는 지역화된 질감 변화(Localized Texture Change)에 대해 더욱 높은 민감도를 제공하지만, 신뢰할 수 있는 확률 추정(Probability Estimation)에 필요한 충분한 픽셀 쌍을 포함하지 않을 수 있다. 큰 윈도우(Large Window)는 더욱 안정적인 통계적 측정값(Stable Statistical Measurement)을 생성하지만, 작은 결함을 불분명하게 만들거나 서로 다른 질감 영역(Distinct Texture Region)을 결합할 수 있다. 따라서 적절한 윈도우 선택(Appropriate Window Selection)은 이미지 해상도(Image Resolution)와 대상 구조의 크기(Target Structure Size)에 의존한다.

하랄릭 특징은 기반 통계적 표현(Underlying Statistical Representation)에서 지역 이진 패턴(Local Binary Patterns, LBP)과 근본적으로 다르다. LBP는 지역적 이웃 영역 내부의 상대적 강도 비교(Relative Intensity Comparison)를 인코딩(Encoding)하는 반면, 하랄릭 분석은 지정된 변위에서 회색조 값 쌍의 결합 분포(Joint Distribution)를 분석한다. LBP는 기본적인 질감 패턴(Elementary Texture Pattern)에 대한 효율적인 기술을 제공하는 반면, 하랄릭 특징은 대비, 의존성(Dependency), 동질성, 통계적 불확실성에 대한 정량적 측정값(Quantitative Measurement)을 제공한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 하랄릭 기술자는 재료 분류, 표면 품질 평가(Surface Quality Assessment), 부식 인식(Corrosion Recognition), 제조 결함 검출(Manufacturing Defect Detection)을 지원할 수 있다. 표면 거칠기(Surface Roughness), 반복적 구조(Repetitive Structure), 지역화된 불규칙성(Localized Irregularity)의 변화는 동시 발생 통계량에서 측정 가능한 차이(Measurable Difference)를 생성할 수 있다. 신뢰할 수 있는 배포(Reliable Deployment)를 위해서는 일관된 조명(Consistent Illumination), 대표성 있는 기준 표본(Representative Reference Sample), 적절한 회색조 양자화(Appropriate Gray-level Quantization), 현실적인 생산 조건(Realistic Production Condition) 전반에 걸친 검증(Validation)이 필요하다.

실제 하랄릭 구현(Practical Haralick Implementation)은 scikit-image와 Mahotas와 같은 컴퓨터 비전 및 과학적 컴퓨팅 라이브러리(Scientific Computing Library)를 통해 제공된다. 이러한 라이브러리는 동시 발생 행렬을 구성하고 통계적 질감 기술자를 계산하기 위한 도구를 제공한다. 특징 정의(Feature Definition), 정규화 규약(Normalization Convention), 회색조 양자화, 수치적 처리(Numerical Handling)의 차이는 결과를 비교하거나 서로 다른 구현 방식 사이에서 학습된 분류기(Trained Classifier)를 이전할 때 세심한 주의를 요구한다.

하랄릭 특징 벡터(Haralick Feature Vector)는 서포트 벡터 머신(Support Vector Machine, SVM), 랜덤 포레스트(Random Forest), 로지스틱 회귀(Logistic Regression), 다층 퍼셉트론(Multilayer Perceptron, MLP)과 같은 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)에 입력될 수 있다. 개별 기술자는 상당히 서로 다른 수치적 범위(Numerical Range)를 가질 수 있으므로 분류기 학습(Classifier Training) 이전에 특징 표준화(Feature Standardization)가 빈번하게 적용된다. 특징 선택(Feature Selection)과 차원 축소(Dimensionality Reduction)는 상관된 통계적 특성(Correlated Statistical Property)으로부터 발생하는 중복 측정값(Redundant Measurement)을 제거하는 데에도 도움을 줄 수 있다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)에서 하랄릭 기술자는 공간적 강도 관계에 대한 명시적인 통계적 정보(Explicit Statistical Information)를 도입함으로써 학습된 표현(Learned Representation)을 보완할 수 있다. 전역 질감 벡터(Global Texture Vector)는 CNN 임베딩(CNN Embedding)과 연결(Concatenation)될 수 있으며, 지역적 하랄릭 특징 맵(Local Haralick Feature Map)은 추가적인 입력 채널(Additional Input Channel)로 활용될 수 있다. 이러한 하이브리드 접근 방식(Hybrid Approach)은 물리적으로 의미 있는 표면 특성(Physically Meaningful Surface Characteristic)이 인식 성능(Recognition Performance)에 기여하는 제한된 데이터 환경(Limited-data Environment)에서 특히 유용할 수 있다.

궁극적으로 하랄릭 질감 특징(Haralick Texture Features)은 2차 공간 통계량(Second-order Spatial Statistics)이 픽셀 강도 관계를 어떻게 해석 가능한 수치적 표현(Interpretable Numerical Representation)으로 변환할 수 있는지를 보여준다. 동시 발생 행렬, 방향성 분석(Directional Analysis), 다중 스케일 표본 추출(Multi-scale Sampling), 확률 정규화(Probability Normalization), 통계적 측정값(Statistical Measurement)의 결합은 고전적 질감 특성화(Classical Texture Characterization)를 위한 체계적인 프레임워크(Systematic Framework)를 확립한다. 이러한 원리는 현대 컴퓨터 비전(Modern Computer Vision), 특징 공학(Feature Engineering), 통계적 기법과 딥러닝을 결합한 하이브리드 시스템(Hybrid Statistical and Deep Learning System)에서도 여전히 중요하게 활용된다.

## 02.14 Laws Texture Energy

![](images/image15.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image16.png){width="7.268055555555556in" height="7.268055555555556in"}

로스 질감 에너지(Laws Texture Energy)는 공간 필터링(Spatial Filtering)과 지역적 통계 집계(Local Statistical Aggregation)를 통해 이미지 질감(Image Texture)을 특성화하도록 설계된 고전적 수작업 특징 추출 기법(Classical Handcrafted Feature Extraction Technique)이다. 인접 픽셀 강도(Neighboring Pixel Intensity)를 직접 비교하는 기법과 달리, 로스 질감 에너지는 사전에 정의된 합성곱 필터(Predefined Convolutional Filter)의 응답을 분석한다. 이러한 응답은 디지털 이미지(Digital Image) 내부의 경계(Edge), 반점(Spot), 잔물결(Ripple), 파동(Wave)과 같은 특징적인 패턴(Characteristic Pattern)을 설명한다.

이러한 기법은 1980년경 케네스 I. 로스(Kenneth I. Laws)가 질감 기반 이미지 분석(Texture-based Image Analysis)과 분할(Segmentation)에 관한 연구의 일환으로 개발하였다. 그의 접근 방식은 비교적 작은 합성곱 마스크(Convolutional Mask)가 지역적 에너지 측정값(Local Energy Measurement)과 결합될 때 의미 있는 질감 특성(Texture Characteristic)을 포착할 수 있음을 입증하였다. 이러한 프레임워크(Framework)는 학습된 합성곱 표현(Learned Convolutional Representation)이 광범위하게 도입되기 이전에 필터 기반 질감 분석(Filter-based Texture Analysis)의 중요한 사례가 되었다.

로스 질감 에너지의 근본적인 원리(Fundamental Principle)는 서로 다른 질감이 특정 공간적 특성(Spatial Characteristic)을 가진 필터에 의해 처리될 때 뚜렷한 응답(Distinctive Response)을 생성한다는 것이다. 반복적인 직선(Repetitive Line)을 포함하는 표면은 방향성 필터(Directional Filter)에 강하게 응답할 수 있는 반면, 입자형 표면(Granular Surface)은 반점 민감 필터(Spot-sensitive Filter)에 더욱 강한 응답을 생성할 수 있다. 이러한 응답을 집계(Aggregation)하면 지역적 질감 구성(Local Texture Composition)에 대한 통계적 표현(Statistical Representation)이 제공된다.

전통적인 로스 필터 뱅크(Conventional Laws Filter Bank)는 각각 5개의 계수(Coefficient)를 포함하는 사전에 정의된 5개의 1차원 벡터(One-dimensional Vector)로 구성된다. 이러한 벡터는 일반적으로 수준(Level), 경계(Edge), 반점(Spot), 파동(Wave), 잔물결(Ripple)로 지정되며, 각각 L5, E5, S5, W5, R5로 약칭된다. 각각의 벡터는 특정한 공간적 응답 특성(Spatial Response Characteristic)을 나타내며, 2차원 합성곱 마스크(Two-dimensional Convolutional Mask)를 구성하기 위한 기본 구성 요소(Building Block)의 역할을 수행한다.

수준 벡터(Level Vector)인 L5는 1, 4, 6, 4, 1의 계수를 포함한다. 이러한 대칭적 구조(Symmetric Structure)는 지역 평균 강도(Local Average Intensity)를 강조하며, 작은 가우시안 필터(Gaussian Filter)와 유사한 평활화 응답(Smoothing Response)을 제공한다. 나머지 네 개의 벡터와 달리 L5의 계수 합계(Coefficient Sum)는 0이 아니다. 결과적으로 두 차원 모두에서 수준 벡터를 포함하는 필터는 지역적 밝기(Local Brightness)와 저주파 이미지 구조(Low-frequency Image Structure)에 관련된 정보를 유지한다.

경계 벡터(Edge Vector)인 E5는 -1, -2, 0, 2, 1의 계수를 포함한다. 이러한 반대칭적 구조(Antisymmetric Structure)는 일정한 강도를 가진 영역(Constant Intensity Region)을 억제하면서 방향성 강도 전이(Directional Intensity Transition)에 대한 응답을 생성한다. 수직으로 교차하는 방향(Perpendicular Direction)의 평활화(Smoothing)와 결합되는 경우 이 벡터는 공간 미분 연산자(Spatial Derivative Operator)와 유사한 경계 민감 응답(Edge-sensitive Response)을 제공하며, 서로 다른 밝기를 가진 영역 사이의 경계(Boundary)를 포착한다.

반점 벡터(Spot Vector)인 S5는 -1, 0, 2, 0, -1의 계수를 포함한다. 이러한 대칭 벡터(Symmetric Vector)는 주변 위치(Surrounding Position)에 대한 지역화된 강도 변화(Localized Intensity Variation)를 강조한다. 이 벡터는 작은 밝거나 어두운 구조(Small Bright or Dark Structure), 입자형 표면 특성(Granular Surface Characteristic), 지역화된 질감 구성 요소(Localized Texture Component)를 식별하는 데 특히 유용하다. 계수의 합이 0인 구조(Zero-sum Structure)는 분석 대상 이웃 영역(Analyzed Neighborhood) 내부의 일정한 강도 오프셋(Constant Intensity Offset)에 대한 민감도(Sensitivity)를 감소시킨다.

파동 벡터(Wave Vector)인 W5는 -1, 2, 0, -2, 1의 계수를 포함한다. 이러한 교대 반대칭 구조(Alternating Antisymmetric Structure)는 전통적인 경계 벡터보다 더욱 복잡한 공간적 강도 변화(Spatial Intensity Variation)에 응답한다. 이러한 응답은 직조 재료(Woven Material), 반복적인 제조 패턴(Repetitive Manufacturing Pattern), 자연 표면 질감(Natural Surface Texture)에서 발생할 수 있는 진동성 질감 구조(Oscillatory Texture Structure)와 교대 강도 전이(Alternating Intensity Transition)를 특성화하는 데 유용하다.

잔물결 벡터(Ripple Vector)인 R5는 1, -4, 6, -4, 1의 계수를 포함한다. 이러한 대칭적 구조는 빠르게 교대하는 계수 부호(Alternating Coefficient Sign)를 포함하며, 비교적 높은 주파수의 강도 변화(High-frequency Intensity Variation)를 강조한다. 이 벡터는 미세한 반복적 구조(Fine Repetitive Structure)와 좁은 간격으로 발생하는 밝기 변화(Closely Spaced Brightness Change)에 특히 민감하지만, 높은 주파수 응답(High-frequency Response)은 센서 잡음(Sensor Noise)과 영상 획득 인공물(Image Acquisition Artifact)에 대한 민감도도 증가시킬 수 있다.

2차원 로스 필터(Two-dimensional Laws Filter)는 1차원 벡터의 외적(Outer Product)을 계산함으로써 구성된다. 5개의 수평 벡터(Horizontal Vector)와 5개의 수직 벡터(Vertical Vector)를 결합하면 각각 5×5개의 계수를 포함하는 총 25개의 합성곱 마스크(Convolutional Mask)가 생성된다. 이러한 분리 가능한 구성(Separable Construction)은 평활화, 방향성 미분(Directional Differentiation), 지역화된 강도 변화, 진동성 응답(Oscillatory Response)의 서로 다른 조합을 가진 필터를 제공한다.

예를 들어 수준 벡터와 경계 벡터를 결합하면 하나의 공간축(Spatial Axis)을 따라 강도 변화를 평활화하면서 수직으로 교차하는 축(Perpendicular Axis)을 따라 발생하는 전이를 강조하는 필터가 생성된다. 두 개의 반점 벡터를 결합하면 두 차원 모두에서 지역화된 구조(Localized Structure)에 민감한 응답이 생성된다. 마찬가지로 파동 벡터와 잔물결 벡터를 포함하는 조합은 반복적 질감 특성(Repetitive Texture Characteristic)과 고주파 질감 특성(High-frequency Texture Characteristic)에 대한 상호 보완적 측정값(Complementary Measurement)을 제공한다.

L5L5 마스크는 두 구성 벡터(Constituent Vector)의 계수 합계가 모두 0이 아니라는 점에서 나머지 마스크와 다르다. 이 마스크는 계수 합이 0인 질감 응답(Zero-sum Texture Response)보다 주로 평활화 응답을 생성한다. 결과적으로 많은 전통적인 로스 질감 에너지 구현(Conventional Laws Texture Energy Implementation)은 최종 질감 기술자(Final Texture Descriptor)에서 이러한 마스크를 제외하고, 지역적 강도 변화와 구조적 특성(Structural Characteristic)을 분석하기 위해 나머지 24개의 필터를 유지한다.

이미지 전처리(Image Preprocessing)는 로스 필터 뱅크를 적용하기 전에 빈번하게 수행된다. 일반적인 절차(Common Procedure)는 이웃 영역 평균 필터(Neighborhood Averaging Filter)를 사용하여 각각의 픽셀 값에서 지역 평균 강도(Local Mean Intensity)를 빼는 것이다. 이러한 연산은 서서히 변화하는 조명(Slowly Varying Illumination)과 배경 밝기(Background Brightness)의 영향을 감소시키며, 후속 합성곱 응답(Subsequent Convolutional Response)이 대규모 강도 변화(Large-scale Intensity Variation)보다 지역적 질감 구조(Local Texture Structure)를 강조할 수 있도록 한다.

지역 평균 차감(Local Mean Subtraction)은 분석 대상 질감의 공간적 스케일(Spatial Scale)에 따라 구성되어야 한다. 지나치게 작은 평균화 이웃 영역(Averaging Neighborhood)은 의미 있는 질감 구성 요소(Meaningful Texture Component)를 제거할 수 있는 반면, 지나치게 큰 이웃 영역은 지역적 조명 변화(Local Illumination Variation)를 충분히 보상하지 못할 수 있다. 따라서 학습(Training), 검증(Validation), 배포(Deployment) 데이터셋 전반에 걸쳐 질감 측정값(Texture Measurement)을 비교할 때 일관된 전처리 매개변수(Consistent Preprocessing Parameter)가 중요하다.

각각의 2차원 로스 마스크(Two-dimensional Laws Mask)는 공간 합성곱(Spatial Convolution)을 통해 전처리된 이미지(Preprocessed Image)에 적용되며, 대응하는 필터 응답 맵(Filter Response Map)을 생성한다. 양수 및 음수 응답 값(Positive and Negative Response Value)은 필터 계수에 대한 서로 다른 강도 배열(Intensity Arrangement)을 나타낸다. 이러한 부호 있는 응답(Signed Response)은 지역적 구조의 극성(Local Structural Polarity)에 대한 정보를 보존하지만, 직접적으로 평균화하는 경우 인접한 양수 응답과 음수 응답 사이에서 상쇄(Cancellation)가 발생할 수 있다.

질감 에너지 측정값(Texture Energy Measurement)은 공간적 집계(Spatial Aggregation) 이전에 부호 있는 필터 응답을 음이 아닌 수량(Nonnegative Quantity)으로 변환함으로써 이러한 상쇄 문제(Cancellation Problem)를 해결한다. 일반적인 접근 방식은 각각의 응답에 대한 절댓값(Absolute Value) 또는 제곱 크기(Squared Magnitude)를 계산한다. 이후 이러한 변환된 값(Transformed Value)에 지역 평균화(Local Averaging) 또는 합산 연산(Summation Operation)을 적용하여 대응하는 질감 구성 요소의 강도를 설명하는 에너지 맵(Energy Map)을 생성한다.

절댓값 응답 에너지(Absolute-response Energy)는 평균 필터 활성화 강도(Average Filter Activation Strength)에 대한 비교적 직접적인 측정값을 제공하는 반면, 제곱 응답 에너지(Squared-response Energy)는 예외적으로 강한 응답(Exceptionally Strong Response)에 더욱 높은 중요도를 부여한다. 선택된 에너지 정의(Energy Definition)는 뚜렷한 구조(Prominent Structure), 잡음(Noise), 이상치(Outlier)에 대한 민감도에 영향을 미친다. 따라서 서로 다른 수학적 정의(Mathematical Definition)를 사용하여 생성된 에너지 측정값이 자동적으로 수치적 동등성(Numerical Equivalence)을 가진다고 간주해서는 안 된다.

지역 에너지 윈도우(Local Energy Window)는 필터 응답이 집계되는 공간적 영역(Spatial Region)을 결정한다. 전통적인 구현 방식(Conventional Implementation)은 15×15 픽셀과 같은 이웃 영역을 사용할 수 있지만, 다른 크기가 선택될 수도 있다. 작은 윈도우(Small Window)는 지역화된 질감 변화(Localized Texture Variation)와 미세한 결함 경계(Fine Defect Boundary)를 보존하는 반면, 큰 윈도우(Large Window)는 지역적 질감 특성(Regional Texture Characteristic)에 대한 더욱 부드럽고 통계적으로 안정적인 추정값(Statistically Stable Estimate)을 생성한다.

따라서 완전한 로스 질감 에너지 파이프라인(Complete Laws Texture Energy Pipeline)은 단일 필터링 이미지(Single Filtered Image)가 아닌 여러 개의 공간적 에너지 맵(Spatial Energy Map)을 생성한다. 각각의 맵은 이미지 전체에 걸쳐 특정 필터 응답의 지역적 강도(Local Strength)를 설명한다. 이러한 맵을 결합하면 서로 다른 채널(Channel)이 상호 보완적인 질감 특성(Complementary Texture Characteristic)을 강조하는 다차원 표현(Multidimensional Representation)이 생성되며, 이는 분할(Segmentation), 분류(Classification), 표면 분석(Surface Analysis)을 위한 구조화된 기반(Structured Basis)을 제공한다.

여러 로스 마스크는 서로 전치된 형태(Transposed Version)를 가지며, 결과적으로 서로 다른 공간축을 따라 관련된 질감 특성을 설명한다. 예를 들어 L5E5와 E5L5는 상호 보완적인 방향성 구조(Complementary Directional Structure)에 응답한다. 이러한 필터의 에너지 측정값을 평균화하면 관련 질감 구성 요소의 전체적인 강도(Overall Strength)에 대한 정보를 유지하면서 수평 및 수직 방향 차이(Horizontal and Vertical Orientation Difference)에 대한 민감도를 감소시킬 수 있다.

L5L5 마스크를 제외하고 전치 필터 쌍(Transposed Filter Pair)을 결합하면 전통적인 24개의 질감 응답 채널(Texture Response Channel)을 14개의 서로 다른 에너지 채널(Distinct Energy Channel)로 감소시킬 수 있다. 이러한 차원 감소(Dimensionality Reduction)는 나머지 네 개의 자기 전치 마스크(Self-transposed Mask)를 보존하고, 상호 보완적인 10개의 마스크 쌍을 결합한다. 그러나 이러한 집계는 부분적인 방향 강건성(Partial Orientation Robustness)만을 제공하며, 완전한 회전 불변성(Complete Rotation Invariance)을 보장하지는 않는다.

에너지 정규화(Energy Normalization)는 필터 마스크가 서로 다른 계수 크기(Coefficient Magnitude)와 응답 특성(Response Characteristic)을 가지기 때문에 또 다른 중요한 고려 사항이다. 필터 계수를 정규화하거나 결과적인 에너지 측정값을 스케일링(Scaling)하면 채널 간 비교 가능성(Inter-channel Comparability)을 향상시킬 수 있다. 학습 데이터(Training Data)에 기반한 특징 표준화(Feature Standardization)는 큰 크기의 에너지 값(Large-magnitude Energy Value)이 거리 기반 분류기(Distance-based Classifier)와 기타 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)에 불균형적으로 영향을 미치는 것을 방지할 수도 있다.

로스 질감 에너지는 전체 이미지에 걸쳐 각각의 에너지 맵에 대한 통계적 요약값(Statistical Summary)을 계산함으로써 전역적으로 표현(Global Representation)될 수 있다. 일반적인 요약값에는 평균(Mean), 표준편차(Standard Deviation), 기타 분포 측정값(Distribution Measurement)이 포함된다. 대안적으로 지역 특징 추출(Regional Feature Extraction)은 사전에 정의된 이미지 영역(Predefined Image Region) 내부에서 개별 에너지 통계량(Energy Statistics)을 계산함으로써 공간적 정보(Spatial Information)를 보존하며, 구조화된 질감 인식(Structured Texture Recognition)에 적합한 특징 벡터(Feature Vector)를 생성한다.

다중 스케일 로스 질감 분석(Multi-scale Laws Texture Analysis)은 서로 다른 해상도(Resolution)의 이미지에 필터 뱅크를 적용하거나 대안적인 필터 크기(Filter Dimension)와 에너지 윈도우 크기(Energy Window Size)를 도입함으로써 구현될 수 있다. 미세 스케일 처리(Fine-scale Processing)는 미시적인 표면 변화(Microscopic Surface Variation)를 강조하는 반면, 거친 스케일 처리(Coarse-scale Processing)는 더욱 넓은 반복적 구조(Broader Repetitive Structure)를 포착한다. 여러 스케일에 걸친 측정값을 결합하면 이질적인 공간적 특성(Heterogeneous Spatial Characteristic)을 포함하는 질감의 표현을 향상시킬 수 있다.

지역 이진 패턴(Local Binary Patterns, LBP)과 비교할 때 로스 질감 에너지는 이진 강도 순서(Binary Intensity Ordering)보다 공간 필터 응답의 크기(Magnitude of Spatial Filter Response)를 강조한다. 하랄릭 질감 특징(Haralick Texture Features)과 비교할 때 로스 질감 에너지는 회색조 동시 발생 확률(Gray-level Co-occurrence Probability)보다 합성곱 응답(Convolutional Response)을 통해 질감을 특성화한다. 이러한 차이점은 세 가지 접근 방식을 지역적 패턴(Local Pattern), 통계적 의존성(Statistical Dependency), 공간 주파수 특성(Spatial Frequency Characteristic)을 설명하기 위한 상호 보완적인 기법(Complementary Method)으로 만든다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 로스 질감 에너지는 표면 검사(Surface Inspection), 재료 식별(Material Identification), 직물 분류(Fabric Classification), 제조 결함 검출(Manufacturing Defect Detection)을 지원할 수 있다. 긁힘(Scratch), 오염(Contamination), 부식(Corrosion), 불규칙한 기계 가공 패턴(Irregular Machining Pattern)은 특정 필터와 관련된 에너지 분포(Energy Distribution)를 변화시킬 수 있다. 지역 에너지 맵은 비정상 영역(Abnormal Region)의 질감 특성이 대표성 있는 정상 표면 패턴(Representative Normal Surface Pattern)과 충분히 다른 경우 해당 영역을 식별하는 데 도움을 줄 수 있다.

질감 분할(Texture Segmentation)은 로스 에너지 맵이 픽셀 수준 또는 영역 수준 분류(Pixel-level or Region-level Classification)에 적합한 공간적으로 분포된 측정값(Spatially Distributed Measurement)을 제공하기 때문에 또 다른 중요한 응용 분야(Application)이다. 각각의 위치는 여러 필터의 에너지 값을 포함하는 벡터(Vector)로 표현될 수 있다. 이후 군집화 알고리즘(Clustering Algorithm) 또는 지도학습 분류기(Supervised Classifier)는 질감 범주(Texture Category)를 할당할 수 있지만, 지역 에너지 집계로 인해 서로 다른 질감 사이의 경계가 흐려질 수 있다.

로스 필터의 계산 효율성(Computational Efficiency)은 분리 가능한 구성(Separable Construction)의 이점을 활용한다. 완전한 5×5 합성곱을 직접 적용하는 대신, 구현 과정에서 수평 및 수직 축(Horizontal and Vertical Axis)을 따라 연속적인 1차원 필터링 연산(One-dimensional Filtering Operation)을 수행할 수 있다. 이러한 접근 방식은 산술 연산 요구량(Arithmetic Requirement)을 감소시키며, 전통적인 중앙처리장치(Central Processing Unit, CPU)와 자원 제약형 임베디드 플랫폼(Resource-constrained Embedded Platform)에서 효율적인 질감 분석을 수행하기 위한 실용적인 기반(Practical Foundation)을 제공한다.

이러한 장점에도 불구하고 로스 질감 에너지는 고정된 필터 설계(Fixed Filter Design), 잡음 민감도(Noise Sensitivity), 스케일 의존성(Scale Dependence)과 관련된 한계(Limitation)를 가진다. 사전에 정의된 마스크는 복잡하고 응용 분야에 특화된 질감 특성(Application-specific Texture Characteristic)에 자동으로 적응할 수 없다. 미세 주파수 필터(Fine-frequency Filter)는 영상 획득 잡음(Acquisition Noise)에 강하게 응답할 수 있으며, 지역 에너지 집계는 작은 구조적 세부 정보(Small Structural Detail)를 불분명하게 만들 수 있다. 따라서 신중한 매개변수 선택(Careful Parameter Selection)과 대표성 있는 검증(Representative Validation)이 필수적이다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)에서 로스 질감 에너지는 합성곱(Convolution) 이후 비선형 변환(Nonlinear Transformation)과 공간적 집계가 수행되는 해석 가능한 사례(Interpretable Example)를 제공한다. 이러한 연산은 학습 기반 특징 추출(Learned Feature Extraction)의 중요한 구성 요소와 유사하지만, 로스 필터는 학습을 통해 최적화되는 대신 고정된 상태로 유지된다. 로스 에너지 맵은 하이브리드 인식 아키텍처(Hybrid Recognition Architecture) 내부에서 상호 보완적인 입력 채널(Complementary Input Channel) 또는 수작업 특징(Handcrafted Feature)으로 활용될 수도 있다.

궁극적으로 로스 질감 에너지(Laws Texture Energy)는 사전에 정의된 공간 필터(Predefined Spatial Filter)와 지역적 통계 측정값(Local Statistical Measurement)이 복잡한 시각적 질감(Complex Visual Texture)을 어떻게 해석 가능한 수치적 표현(Interpretable Numerical Representation)으로 변환할 수 있는지를 보여준다. 분리 가능 합성곱(Separable Convolution), 필터 뱅크(Filter Bank), 응답 변환(Response Transformation), 에너지 집계(Energy Aggregation), 정규화(Normalization)의 결합은 고전적 질감 분석(Classical Texture Analysis)을 위한 중요한 기반을 확립하며, 현대 합성곱 특징 학습(Modern Convolutional Feature Learning)과의 개념적 연결 관계(Conceptual Connection)를 제공한다.

## 02.15 Texture Analysis and Statistical Features

![](images/image17.png){width="7.268055555555556in" height="7.268055555555556in"}

질감 분석(Texture Analysis)은 디지털 이미지(Digital Image) 내부의 강도(Intensity), 색상(Color), 구조적 패턴(Structural Pattern)의 공간적 구성(Spatial Organization)을 특성화하는 고전적 컴퓨터 비전(Classical Computer Vision)의 근본적인 분야이다. 주로 기하학적 형태(Geometric Shape)에 기반하는 객체 인식(Object Recognition)과 달리, 질감 분석은 시각적 요소(Visual Element)가 이미지 영역(Image Region) 전체에 걸쳐 어떻게 분포하고 반복되는지를 분석한다. 이러한 특성은 표면 특성(Surface Property), 재료 구성(Material Composition), 구조적 규칙성(Structural Regularity)에 대한 중요한 정보를 제공한다.

시각적 질감(Visual Texture)은 지역적 강도 변화(Local Intensity Variation), 반복적 구조(Repetitive Structure), 방향성 배열(Directional Arrangement), 공간적 의존성(Spatial Dependency)의 조합으로부터 형성된다. 매끄러운 표면(Smooth Surface)은 비교적 균일한 픽셀 값(Uniform Pixel Value)을 나타낼 수 있는 반면, 거칠거나 입자형 표면(Rough or Granular Surface)은 더욱 불규칙한 강도 분포(Irregular Intensity Distribution)를 생성한다. 통계적 질감 분석(Statistical Texture Analysis)은 이러한 정성적 시각 특성(Qualitative Visual Characteristic)을 계산적으로 비교하고 처리할 수 있는 수치적 측정값(Numerical Measurement)으로 변환한다.

통계적 질감 기술자(Statistical Texture Descriptor)는 일반적으로 이미지 픽셀 사이에서 분석하는 관계에 따라 분류된다. 1차 통계량(First-order Statistics)은 공간적 배열(Spatial Arrangement)을 고려하지 않고 개별 강도 분포(Individual Intensity Distribution)를 설명한다. 2차 통계량(Second-order Statistics)은 픽셀 쌍(Pixel Pair) 사이의 관계를 특성화하는 반면, 고차 통계량(Higher-order Statistics)은 여러 픽셀 또는 지역적 구조 측정값(Local Structural Measurement)의 조합을 포함하는 더욱 복잡한 구성(Complex Configuration)을 분석한다.

1차 통계 특징(First-order Statistical Feature)은 일반적으로 이미지 또는 선택된 영역(Selected Region)의 강도 히스토그램(Intensity Histogram)으로부터 계산된다. 히스토그램(Histogram)은 개별 강도 수준(Individual Intensity Level)의 발생 빈도(Frequency)를 기록하며, 분석 대상 영역(Analyzed Region)의 전체적인 밝기 특성(Overall Brightness Characteristic)을 설명하는 확률 분포(Probability Distribution)를 제공한다. 일반적인 1차 기술자에는 평균(Mean), 분산(Variance), 표준편차(Standard Deviation), 왜도(Skewness), 첨도(Kurtosis), 엔트로피(Entropy), 균일성(Uniformity)이 포함된다.

평균 강도(Mean Intensity)는 이미지 영역 내부에 존재하는 픽셀의 평균 밝기(Average Brightness)를 나타낸다. 이러한 측정값은 전체적인 조명(Overall Illumination)과 표면 반사율(Surface Reflectance)에 대한 유용한 정보를 제공하지만, 공간적 질감 구성(Spatial Texture Organization)을 직접적으로 설명하지는 않는다. 상당히 서로 다른 구조적 패턴을 포함하는 두 영역이 동일한 평균 강도(Identical Mean Intensity)를 나타낼 수 있으며, 이는 단순한 밝기 통계량(Simple Brightness Statistics)에만 의존하는 접근 방식의 한계(Limitation)를 보여준다.

분산과 표준편차는 평균값(Mean Value)을 중심으로 픽셀 강도가 분산되는 정도(Dispersion)를 특성화한다. 상당한 밝기 변화(Brightness Variation)를 포함하는 영역은 일반적으로 비교적 균일한 영역(Relatively Uniform Region)보다 더 큰 분산 값(Variance Value)을 생성한다. 이러한 측정값은 질감 판별(Texture Discrimination)과 표면 검사(Surface Inspection)를 지원할 수 있지만, 유사한 강도 분포를 생성하는 서로 다른 공간적 배열을 독립적으로 구별할 수는 없다.

왜도(Skewness)는 강도 분포의 비대칭성(Asymmetry)을 설명하는 반면, 첨도(Kurtosis)는 분포의 꼬리 특성(Tail Behavior)과 극단적인 강도 편차(Extreme Intensity Deviation)에 대한 민감도(Sensitivity)를 특성화한다. 이러한 고차 통계적 모멘트(Higher Statistical Moment)는 평균과 분산만으로 획득할 수 없는 정보를 제공한다. 그러나 작은 이미지 영역(Small Image Region) 또는 강도 변화가 매우 적은 분포에서 계산되는 경우 이러한 측정값은 불안정해질 수 있다.

히스토그램 엔트로피(Histogram Entropy)는 픽셀 강도 분포와 관련된 불확실성(Uncertainty)을 측정한다. 광범위하고 비교적 균형 잡힌 강도 값의 분포(Balanced Distribution of Intensity Values)를 포함하는 영역은 일반적으로 적은 수의 강도 값이 지배적인 영역보다 높은 엔트로피를 나타낸다. 그럼에도 불구하고 1차 엔트로피(First-order Entropy)는 히스토그램을 변경하지 않고 픽셀을 재배열(Pixel Rearrangement)하는 경우에도 동일하게 유지되므로 공간적 복잡도(Spatial Complexity)를 직접적으로 측정하지는 않는다.

2차 통계적 질감 분석(Second-order Statistical Texture Analysis)은 인접 픽셀(Neighboring Pixel) 사이의 공간적 관계(Spatial Relationship)를 분석함으로써 이러한 한계를 해결한다. 회색조 동시 발생 행렬(Gray-Level Co-occurrence Matrix, GLCM)은 지정된 거리(Distance)와 방향(Direction)에서 강도 값의 결합 발생(Joint Occurrence)을 기록하기 위한 대표적인 프레임워크(Framework)를 제공한다. 이러한 행렬로부터 도출된 통계적 측정값(Statistical Measurement)은 공간적 대비(Spatial Contrast), 동질성(Homogeneity), 상관관계(Correlation), 기타 지역적 강도 관계(Local Intensity Relationship)의 특성을 설명한다.

하랄릭 질감 특징(Haralick Texture Features)은 체계적인 통계적 기술자(Statistical Descriptor)의 집합을 통해 동시 발생 분석(Co-occurrence Analysis)을 확장한다. 이러한 측정값은 쌍을 이루는 회색조 분포(Paired Gray-level Distribution)의 집중도(Concentration), 분산 정도(Dispersion), 불확실성(Uncertainty), 의존성(Dependency)을 정량화한다. 여러 공간적 변위(Spatial Displacement)에 걸쳐 이러한 특징을 계산함으로써 컴퓨터 비전 시스템(Computer Vision System)은 유사한 강도 히스토그램을 나타내지만 서로 다른 공간적 구성 패턴(Spatial Organization Pattern)을 가진 질감을 구별할 수 있다.

지역 이진 패턴(Local Binary Patterns, LBP)은 이웃 영역 강도 비교(Neighborhood Intensity Comparison)에 기반한 대안적인 통계적 표현(Alternative Statistical Representation)을 제공한다. 각각의 지역적 구성(Local Configuration)은 이진 패턴(Binary Pattern)으로 인코딩(Encoding)되며, 이러한 패턴의 빈도 분포(Frequency Distribution)는 질감 기술자(Texture Descriptor)를 형성한다. 동시 발생 분석과 달리 LBP는 상대적 강도 순서(Relative Intensity Ordering)와 기본적인 지역 구조(Elementary Local Structure)를 강조하며, 적절한 표본 추출 조건(Sampling Condition)에서 엄격한 단조 증가 강도 변환(Strictly Increasing Intensity Transformation)에 대한 유용한 강건성(Robustness)을 제공한다.

로스 질감 에너지(Laws Texture Energy)는 지역적 질감 구성(Local Texture Composition)을 특성화하기 위해 공간 필터링(Spatial Filtering)과 통계적 집계(Statistical Aggregation)를 결합한다. 사전에 정의된 합성곱 마스크(Predefined Convolutional Mask)는 경계(Edge), 반점(Spot), 파동(Wave), 잔물결(Ripple)과 관련된 응답(Response)을 생성한다. 지역적 에너지 측정값(Local Energy Measurement)은 이러한 응답의 강도를 요약하며, 서로 다른 구조적 구성 요소(Structural Component)가 이미지 또는 선택된 영역 전체에 걸쳐 어떻게 분포하는지를 설명하는 특징 맵(Feature Map)을 생성한다.

지역적 통계 분석(Local Statistical Analysis)은 공간적 이웃 영역(Spatial Neighborhood) 내부에서 기술자를 계산함으로써 전역 질감 측정(Global Texture Measurement)을 확장한다. 슬라이딩 윈도우(Sliding Window)는 지역 평균(Local Mean), 분산, 엔트로피 또는 기타 통계적 특성(Statistical Property)에 대한 맵을 생성할 수 있다. 이러한 맵은 특정 질감 특성이 어느 위치에서 발생하는지에 대한 정보를 보존하며, 지역화된 결함 검출(Localized Defect Detection), 재료 경계 식별(Material Boundary Identification), 이질적 표면 분할(Heterogeneous Surface Segmentation)에 특히 유용하다.

통계 분석 윈도우(Statistical Analysis Window)의 크기는 공간적 위치 특정 능력(Spatial Localization)과 측정 신뢰성(Measurement Reliability) 사이의 관계를 결정한다. 작은 윈도우(Small Window)는 미세한 질감 변화(Fine Texture Variation)를 포착할 수 있지만, 안정적인 통계적 추정(Stable Statistical Estimation)에 필요한 충분한 관측값(Observation)을 포함하지 않을 수 있다. 큰 윈도우(Large Window)는 일반적으로 더욱 신뢰할 수 있는 분포를 생성하지만, 작은 구조에 대한 민감도를 감소시키고 잠재적으로 서로 다른 여러 질감 영역(Distinct Texture Region)을 결합할 수 있다.

다중 스케일 질감 분석(Multi-scale Texture Analysis)은 시각적 질감이 서로 다른 공간 해상도(Spatial Resolution)의 구조를 빈번하게 포함한다는 특성을 고려한다. 미세 스케일 측정값(Fine-scale Measurement)은 작은 표면 불규칙성(Small Surface Irregularity)을 강조하는 반면, 거친 스케일 측정값(Coarse-scale Measurement)은 더욱 넓은 반복적 패턴(Broader Repetitive Pattern)과 지역적 구성(Regional Organization)을 포착한다. 여러 스케일의 통계적 기술자를 결합하면 단일 이웃 영역 구성(Single Neighborhood Configuration)에 의존하는 것보다 복잡한 질감(Complex Texture)에 대한 더욱 포괄적인 표현(Comprehensive Representation)을 제공할 수 있다.

방향성 질감 분석(Directional Texture Analysis)은 통계적 특성이 공간적 방향(Spatial Orientation)에 따라 변화하는지를 분석한다. 정렬된 섬유(Aligned Fiber), 기계 가공 흔적(Machining Mark), 반복적인 방향성 구조(Repetitive Directional Structure)를 포함하는 재료는 빈번하게 비등방성 질감 특성(Anisotropic Texture Characteristic)을 나타낸다. 여러 방향에 걸쳐 기술자를 계산하면 이러한 방향성 정보(Directional Information)를 보존할 수 있으며, 방향별 측정값(Orientation-specific Measurement)을 집계하면 객체 정렬(Object Alignment)의 변화에 대한 부분적인 강건성(Partial Robustness)을 제공할 수 있다.

통계적 질감 기술자는 통합된 특징 벡터(Unified Feature Vector)로 결합되기 전에 빈번하게 정규화(Normalization)와 표준화(Standardization)를 요구한다. 서로 다른 측정값은 상당히 다른 수치적 범위(Numerical Range), 단위(Unit), 분포 특성(Distribution Characteristic)을 나타낼 수 있다. 적절한 스케일링(Appropriate Scaling)은 특히 히스토그램 통계량(Histogram Statistics), 동시 발생 특징(Co-occurrence Feature), 필터 에너지 측정값(Filter Energy Measurement)을 결합할 때 개별 기술자가 후속 거리 계산(Distance Calculation)이나 분류기 학습(Classifier Training)에 지배적인 영향을 미치는 것을 방지한다.

실제 질감 인식 시스템(Practical Texture Recognition System)에서 특징 선택(Feature Selection)과 차원 축소(Dimensionality Reduction)는 중복되거나 정보량이 낮은 통계적 측정값(Redundant or Weakly Informative Statistical Measurement)을 제거하는 데 도움을 줄 수 있다. 상관된 기술자(Correlated Descriptor)는 판별 능력(Discrimination)의 상당한 향상을 제공하지 않으면서 계산 요구량(Computational Requirement)을 증가시킬 수 있다. 통제된 검증(Controlled Validation)을 통해 상호 보완적인 특징(Complementary Feature)을 선택하면 더욱 압축된 표현(Compact Representation)을 생성할 수 있으며, 사용 가능한 학습 데이터셋(Training Dataset)이 비교적 작은 경우 일반화 성능(Generalization Performance)을 향상시킬 수 있다.

통계적 질감 특징은 산업용 검사(Industrial Inspection), 재료 식별(Material Identification), 의료 영상(Medical Imaging), 원격 탐사(Remote Sensing), 로봇 인지(Robotic Perception)에서 여전히 중요한 가치를 가진다. 이러한 특징의 해석 가능성(Interpretability)은 엔지니어가 수치적 측정값을 관찰 가능한 표면 특성(Observable Surface Characteristic)과 연관시킬 수 있도록 한다. 그러나 신뢰할 수 있는 성능(Reliable Performance)을 위해서는 대표성 있는 데이터셋(Representative Dataset), 일관된 영상 획득(Consistent Image Acquisition), 적절한 공간적 스케일(Appropriate Spatial Scale), 조명(Illumination), 잡음(Noise), 기하학적 변환(Geometric Transformation)에 대한 민감도의 신중한 평가가 필요하다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 학습 데이터(Training Data)로부터 질감 표현(Texture Representation)을 직접 학습하지만, 고전적 통계 특징(Classical Statistical Feature)은 측정 가능한 이미지 특성(Measurable Image Property)에 대한 상호 보완적인 정보를 제공한다. 하이브리드 아키텍처(Hybrid Architecture)는 수작업 통계적 기술자(Handcrafted Statistical Descriptor)와 학습된 특징 임베딩(Learned Feature Embedding)을 결합하거나 지역적 통계 맵(Local Statistical Map)을 추가적인 입력 채널(Additional Input Channel)로 통합할 수 있다. 궁극적으로 질감 분석은 해석 가능한 특징 공학(Interpretable Feature Engineering)과 현대 데이터 기반 시각 표현 학습(Modern Data-driven Visual Representation Learning) 사이의 중요한 연결 관계를 확립한다.

## 02.16 Local Statistical Filters

![](images/image18.png){width="7.268055555555556in" height="7.268055555555556in"}

지역 통계 필터(Local Statistical Filter)는 공간적 이웃 영역(Spatial Neighborhood) 내부에서 픽셀 강도(Pixel Intensity)의 통계적 특성(Statistical Property)을 특성화하는 고전적 이미지 처리 연산자(Classical Image Processing Operator)이다. 주로 픽셀 값의 가중 결합(Weighted Combination)을 계산하는 전통적인 합성곱 필터(Convolutional Filter)와 달리, 지역 통계 필터는 평균(Mean), 분산(Variance), 표준편차(Standard Deviation), 중앙값(Median), 엔트로피(Entropy), 고차 통계적 모멘트(Higher-order Statistical Moment)를 포함하는 더욱 광범위한 측정값(Measurement)을 계산할 수 있다.

지역 통계 필터링(Local Statistical Filtering)의 근본적인 원리(Fundamental Principle)는 각각의 픽셀 주변에 이웃 영역(Neighborhood)을 정의하고, 해당 이웃 영역에 포함된 강도 값(Intensity Value)으로부터 통계적 측정값(Statistical Measurement)을 계산하는 과정을 포함한다. 계산된 값은 출력 이미지(Output Image)의 대응하는 공간적 위치(Spatial Location)에 할당된다. 입력 이미지(Input Image) 전체에 걸쳐 이러한 연산을 반복하면 지역적 이미지 특성(Local Image Characteristic)의 공간적 분포(Spatial Distribution)를 보존하는 통계적 특징 맵(Statistical Feature Map)이 생성된다.

지역적 이웃 영역(Local Neighborhood)은 일반적으로 처리 대상 픽셀을 중심으로 하는 직사각형 또는 정사각형 윈도우(Rectangular or Square Window)를 사용하여 정의된다. 일반적인 윈도우 크기(Window Dimension)는 3×3, 5×5, 7×7 및 더욱 큰 구성을 포함한다. 대상 구조(Target Structure)의 공간적 특성(Spatial Characteristic)이 더욱 특화된 통계 분석(Specialized Statistical Analysis)을 요구하는 경우 원형 또는 타원형 영역(Circular or Elliptical Region)과 같은 대안적인 이웃 영역의 기하학적 형태(Neighborhood Geometry)가 사용될 수도 있다.

지역 평균 필터(Local Mean Filter)는 각각의 이웃 영역 내부에서 픽셀 강도의 산술 평균(Arithmetic Mean)을 계산한다. 이러한 연산은 작은 강도 변동(Small Intensity Fluctuation)을 감소시키고 고주파 변화(High-frequency Variation)를 억제함으로써 입력 이미지의 평활화된 표현(Smoothed Representation)을 생성한다. 질감 분석(Texture Analysis)에 적용되는 경우 결과적인 평균 맵(Mean Map)은 지역적 밝기(Local Brightness)의 공간적 분포를 설명하며, 지역적 조명(Regional Illumination)과 표면 반사율(Surface Reflectance)에 대한 정보를 제공할 수 있다.

지역 분산 필터(Local Variance Filter)는 이웃 영역의 평균값(Neighborhood Mean)을 중심으로 픽셀 강도가 분산되는 정도(Dispersion)를 측정한다. 비교적 균일한 강도 값(Uniform Intensity Value)을 포함하는 영역은 일반적으로 낮은 분산 응답(Low Variance Response)을 생성하는 반면, 뚜렷한 강도 변화(Pronounced Intensity Variation)를 포함하는 영역은 더욱 높은 응답을 생성한다. 결과적으로 지역 분산 맵(Local Variance Map)은 질감이 있는 표면(Textured Surface), 구조적 경계(Structural Boundary), 표면 불규칙성(Surface Irregularity), 잠재적인 제조 결함(Potential Manufacturing Defect)을 포함하는 영역을 식별하는 데 유용하다.

지역 분산(Local Variance)은 픽셀 강도 제곱의 평균(Mean of Squared Pixel Intensities)과 평균 강도의 제곱(Square of Mean Intensity) 사이의 관계를 사용하여 효율적으로 계산될 수 있다. 이러한 수학적 표현(Formulation)은 두 개의 지역 평균화 연산(Local Averaging Operation)을 수행한 이후 원소별 산술 연산(Elementwise Arithmetic)을 적용함으로써 분산 추정(Variance Estimation)을 가능하게 한다. 특히 거의 균일한 이미지 영역(Nearly Uniform Image Region)에서는 서로 유사한 두 값을 빼는 과정에서 반올림 오차(Rounding Error)가 발생할 수 있으므로 구현 과정에서 적절한 수치 정밀도(Numerical Precision)를 사용해야 한다.

지역 표준편차 필터(Local Standard Deviation Filter)는 지역 분산의 제곱근(Square Root)을 계산한다. 분산과 달리 표준편차는 원본 이미지(Original Image)와 동일한 강도 단위(Intensity Unit)로 표현되므로 수치적 해석(Numerical Interpretation)이 더욱 직관적이다. 지역 표준편차 맵(Local Standard Deviation Map)은 표면 거칠기(Surface Roughness), 지역적 대비(Local Contrast), 구조적 변화(Structural Variation) 또는 영상 획득 잡음(Image Acquisition Noise)과 관련된 강도 변동(Intensity Fluctuation)을 특성화하는 데 빈번하게 사용된다.

중앙값 필터(Median Filter)는 정렬된 이웃 영역(Sorted Neighborhood) 내부에서 중앙에 위치하는 강도 값(Middle Intensity Value)을 계산한다. 산술 평균과 달리 중앙값은 고립된 극단값(Isolated Extreme Value)에 비교적 둔감하므로 임펄스 잡음(Impulse Noise)을 효과적으로 억제할 수 있다. 중앙값 필터링(Median Filtering)은 일반적으로 이미지 복원(Image Restoration)과 관련되지만, 대표적인 지역 강도(Representative Local Intensity)에 대한 강건한 추정값(Robust Estimate)을 제공함으로써 통계적 질감 분석(Statistical Texture Analysis)을 지원할 수도 있다.

지역 최솟값 및 최댓값 필터(Local Minimum and Maximum Filter)는 각각의 이웃 영역 내부에서 가장 작거나 가장 큰 강도 값을 식별한다. 이러한 연산은 지역적 이미지 영역(Local Image Region)의 하한 및 상한 강도 경계(Lower and Upper Intensity Boundary)를 설명하며, 호환되는 이웃 영역 정의(Compatible Neighborhood Definition)가 사용되는 경우 회색조 형태학적 침식 및 팽창(Grayscale Morphological Erosion and Dilation)에 대응한다. 이러한 응답은 지역화된 어두운 구조(Localized Dark Structure), 밝은 구조(Bright Structure), 극단적인 강도 변화(Extreme Intensity Variation)를 드러낼 수 있다.

지역 범위 필터(Local Range Filter)는 이웃 영역 내부에서 최대 강도 값(Maximum Intensity Value)과 최소 강도 값(Minimum Intensity Value) 사이의 차이를 계산한다. 이러한 측정값은 통계적 모멘트(Statistical Moment)를 계산하지 않고도 지역적 강도 대비(Local Intensity Contrast)에 대한 단순한 추정값(Simple Estimate)을 제공한다. 그러나 범위(Range)는 극단값(Extreme Value)에만 의존하기 때문에 고립된 잡음(Isolated Noise), 결함 픽셀(Defective Pixel), 예상하지 못한 강도 이상치(Unexpected Intensity Outlier)에 매우 민감할 수 있다.

지역 백분위수 필터(Local Percentile Filter)는 이웃 영역 분포(Neighborhood Distribution) 내부에서 지정된 위치에 해당하는 강도 값을 선택함으로써 최솟값, 중앙값, 최댓값 필터링(Minimum, Median, and Maximum Filtering)을 일반화한다. 예를 들어 75번째 백분위수(75th Percentile)와 25번째 백분위수(25th Percentile) 사이의 차이는 지역 사분위 범위(Local Interquartile Range)를 생성한다. 이러한 측정값은 간헐적으로 발생하는 극단값이 전통적인 범위 측정값(Conventional Range Measurement)을 왜곡할 수 있는 상황에서 강도 분산 정도(Intensity Dispersion)에 대한 더욱 강건한 특성화(Robust Characterization)를 제공한다.

지역 엔트로피 필터(Local Entropy Filter)는 각각의 공간적 이웃 영역 내부에서 강도 분포(Intensity Distribution)와 관련된 불확실성(Uncertainty)을 측정한다. 이러한 계산은 일반적으로 지역 강도 히스토그램(Local Intensity Histogram)을 구성하고, 히스토그램을 확률 분포(Probability Distribution)로 정규화(Normalization)한 이후 엔트로피 함수(Entropy Function)를 적용하는 과정을 요구한다. 다양하고 비교적 균형 잡힌 강도 분포(Balanced Intensity Distribution)를 포함하는 영역은 동질적인 영역(Homogeneous Region)보다 높은 엔트로피 응답(Entropy Response)을 생성하는 경향이 있다.

지역 왜도(Local Skewness)는 이웃 영역 강도 분포의 비대칭성(Asymmetry)을 측정한다. 양의 왜도(Positive Skewness)는 높은 강도 값을 향해 비교적 길게 확장된 꼬리(Extended Tail)를 가진 분포를 나타내는 반면, 음의 왜도(Negative Skewness)는 낮은 강도 값을 향해 확장된 꼬리를 나타낸다. 이러한 측정값은 지역화된 밝거나 어두운 불규칙성(Localized Bright or Dark Irregularity)을 특성화하는 데 도움을 줄 수 있지만, 신뢰할 수 있는 추정(Reliable Estimation)을 위해서는 충분한 강도 변화와 적절한 관측값의 개수(Number of Observations)가 필요하다.

지역 첨도(Local Kurtosis)는 이웃 영역 강도 분포의 4차 표준화 모멘트(Fourth Standardized Moment)를 설명하며, 극단적인 강도 편차(Extreme Intensity Deviation)에 특히 민감하다. 이러한 측정값은 비정상적인 표면 구조(Unusual Surface Structure)와 지역화된 강도 이상 현상(Localized Intensity Anomaly)에 대한 상호 보완적 정보(Complementary Information)를 제공할 수 있다. 그러나 작은 이웃 영역 또는 거의 균일한 영역에서는 첨도 추정값(Kurtosis Estimate)이 불안정해질 수 있으므로 신중한 수치적 처리(Numerical Handling)와 적절한 통계적 규약(Statistical Convention)이 필요하다.

변동계수(Coefficient of Variation, CV)는 표준편차를 평균 강도로 나눔으로써 지역적 강도 분산 정도(Local Intensity Dispersion)에 대한 상대적 측정값(Relative Measurement)을 제공한다. 이러한 정규화는 적절한 조건에서 곱셈적 밝기 변화(Multiplicative Brightness Change)에 대한 민감도(Sensitivity)를 감소시킬 수 있다. 그럼에도 불구하고 평균값이 0에 가까운 이웃 영역은 특별한 처리(Special Handling)가 필요하며, 결과적인 측정값은 일반적으로 덧셈적 조명 변화(Additive Illumination Change)에 대한 불변성(Invariance)을 가지지 않는다.

이웃 영역 크기(Neighborhood Size)의 선택은 지역 통계 필터링에서 근본적인 설계 고려 사항(Fundamental Design Consideration)을 나타낸다. 작은 이웃 영역(Small Neighborhood)은 미세한 공간적 세부 정보(Fine Spatial Detail)를 보존하고 지역화된 변화(Localized Change)에 대해 더욱 높은 민감도를 제공하지만, 통계적 추정값(Statistical Estimate)이 상당히 변동할 수 있다. 큰 이웃 영역(Large Neighborhood)은 통계적 안정성(Statistical Stability)을 향상시키는 반면, 작은 결함을 불분명하게 만들고 공간적 위치 특정 능력(Spatial Localization)을 감소시키며 서로 다른 질감 특성(Texture Characteristic)을 포함하는 영역을 결합할 가능성이 있다.

가중 통계 필터(Weighted Statistical Filter)는 개별 픽셀에 서로 다른 중요도(Importance)를 할당함으로써 전통적인 이웃 영역 분석(Conventional Neighborhood Analysis)을 확장한다. 예를 들어 가우시안 가중치(Gaussian Weighting)는 이웃 영역의 중심(Center of Neighborhood)에 가까운 픽셀을 강조하면서 더욱 멀리 떨어진 관측값의 영향을 감소시킨다. 가중 평균 및 분산 측정값(Weighted Mean and Variance Measurement)은 균일한 가중치가 적용된 직사각형 윈도우(Uniformly Weighted Rectangular Window)보다 더욱 부드러운 공간적 전이(Spatial Transition)와 지역화된 통계적 표현(Localized Statistical Representation)을 제공할 수 있다.

경계 처리(Boundary Handling)는 통계적 이웃 영역(Statistical Neighborhood)이 입력 이미지의 경계(Image Boundary)를 벗어나는 경우 필요하다. 일반적인 전략에는 제로 패딩(Zero Padding), 반사 패딩(Reflection Padding), 복제 패딩(Replication Padding), 유효 픽셀(Valid Pixel)로 계산 범위를 제한하는 방식이 포함된다. 각각의 전략은 이미지 경계 주변의 통계적 측정값에 영향을 미치므로 특징 맵을 비교하거나 학습된 인식 시스템(Trained Recognition System)을 배포할 때 일관된 경계 처리 규약(Consistent Boundary Convention)이 중요하다.

지역 통계 필터는 회색조 이미지(Grayscale Image)에만 적용되는 것이 아니라 서로 다른 색상 채널(Color Channel)에 독립적으로 적용될 수 있다. RGB, HSV 또는 LAB 색상 공간(Color Space)에서 통계적 측정값을 계산하면 지역적 색채 변화(Local Chromatic Variation)와 밝기 분포(Brightness Distribution)에 대한 정보가 제공된다. 이러한 다중 채널 표현(Multi-channel Representation)은 각각의 채널에 대한 통계적 특성이 적절하게 고려되는 경우 유사한 회색조 질감(Grayscale Texture)을 가지지만 서로 다른 색상 특성(Color Characteristic)을 나타내는 재료를 구별할 수 있다.

다중 스케일 지역 통계 필터링(Multi-scale Local Statistical Filtering)은 여러 이웃 영역 크기 또는 이미지 해상도(Image Resolution)를 사용하여 통계적 특징 맵을 계산하는 과정을 포함한다. 작은 스케일의 측정값(Small-scale Measurement)은 미세한 강도 변동(Fine Intensity Fluctuation)을 강조하는 반면, 더 큰 스케일의 측정값(Larger-scale Measurement)은 더욱 넓은 질감 구성(Broader Texture Organization)과 지역적 밝기 변화(Regional Brightness Variation)를 포착한다. 이러한 측정값을 결합하면 서로 다른 특징적 공간 크기(Characteristic Spatial Dimension)를 가진 구조를 포함하는 이미지에 대한 더욱 포괄적인 표현(Comprehensive Representation)이 생성된다.

지역 통계 필터는 경계 검출기(Edge Detector), 그래디언트 연산자(Gradient Operator), 가보르 필터(Gabor Filter), 기타 공간 필터링 기법(Spatial Filtering Technique)에 의해 생성된 중간 특징 맵(Intermediate Feature Map)에도 적용될 수 있다. 결과적인 통계적 측정값은 원시 픽셀 강도 분포(Raw Pixel Intensity Distribution)를 설명하는 대신 구조적 응답(Structural Response)의 지역적 분포(Local Distribution)를 특성화한다. 이러한 접근 방식은 통계적 질감 분석을 방향(Orientation), 주파수(Frequency), 공간적 복잡도(Spatial Complexity)에 대한 더욱 풍부한 표현(Richer Representation)으로 확장한다.

선형 및 비선형 지역 통계 필터(Linear and Nonlinear Local Statistical Filter) 사이에는 중요한 차이점이 존재한다. 균일한 가중치가 적용된 평균 필터링(Uniformly Weighted Mean Filtering)은 합성곱(Convolution)을 통해 구현될 수 있는 선형 연산(Linear Operation)인 반면, 중앙값, 분산, 엔트로피, 백분위수 필터링(Percentile Filtering)은 비선형 변환(Nonlinear Transformation)을 포함한다. 이러한 비선형 연산(Nonlinear Operation)은 일반적으로 단일 고정 선형 합성곱 커널(Single Fixed Linear Convolutional Kernel)로 표현할 수 없는 분포 특성(Distribution Characteristic)을 포착한다.

통계 필터가 고해상도 이미지(High-resolution Image) 또는 실시간 비전 시스템(Real-time Vision System)에 적용되는 경우 계산 효율성(Computational Efficiency)은 더욱 중요해진다. 적분 이미지(Integral Image)는 직사각형 이웃 영역의 합계(Rectangular Neighborhood Sum)와 강도 제곱의 합계(Squared-intensity Sum)를 효율적으로 계산할 수 있도록 하며, 분리 가능한 평균화 필터(Separable Averaging Filter)는 중복 계산(Redundant Computation)을 감소시킨다. 슬라이딩 히스토그램(Sliding Histogram)은 분석 윈도우(Analysis Window)가 이동할 때 지역적 분포를 갱신함으로써 엔트로피와 백분위수 계산(Percentile Calculation)을 가속화할 수 있다.

수치적 안정성(Numerical Stability)은 지역 통계적 측정값을 구현할 때 또 다른 필수적인 고려 사항이다. 정수 산술 연산(Integer Arithmetic)은 강도 제곱 계산(Squared-intensity Calculation) 과정에서 오버플로(Overflow)를 발생시킬 수 있으며, 부동소수점 상쇄(Floating-point Cancellation)는 작은 음수 분산 추정값(Negative Variance Estimate)을 발생시킬 수 있다. 지역 분산이 0에 가까워지는 경우 고차 모멘트(Higher-order Moment)는 정의되지 않을 수 있다. 따라서 적절한 데이터 유형(Data Type), 수치적 보호 조치(Numerical Safeguard), 퇴화된 이웃 영역(Degenerate Neighborhood)에 대한 일관된 처리가 필요하다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 지역 통계 필터는 표면 검사(Surface Inspection), 오염 검출(Contamination Detection), 재료 분류(Material Classification), 품질 평가(Quality Assessment)를 위한 해석 가능한 측정값(Interpretable Measurement)을 제공한다. 지역 분산은 불규칙한 표면 영역(Irregular Surface Region)을 드러낼 수 있으며, 엔트로피는 질감 다양성(Texture Diversity)의 변화를 강조하고, 백분위수 기반 측정값(Percentile-based Measurement)은 비정상적인 강도 분포(Unusual Intensity Distribution)를 식별할 수 있다. 이러한 기법의 효과는 통제된 영상 획득 조건(Controlled Imaging Condition)과 정상 및 결함 표면(Acceptable and Defective Surface)에 대한 대표성 있는 사례(Representative Example)에 의존한다.

지역 통계 특징 맵(Local Statistical Feature Map)은 후속 분류(Classification) 또는 분할(Segmentation)을 위한 다차원 표현(Multidimensional Representation)으로 결합될 수 있다. 각각의 픽셀 또는 이미지 영역은 평균, 분산, 엔트로피, 범위 및 기타 측정값을 포함하는 벡터(Vector)로 표현될 수 있다. 특징 정규화(Feature Normalization)와 특징 선택(Feature Selection)은 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)을 적용하기 전에 이러한 상호 보완적 기술자(Complementary Descriptor) 사이의 균형을 유지하고 중복성(Redundancy)을 감소시키는 데 도움을 준다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 지역 통계 맵(Local Statistical Map)을 추가적인 입력 채널(Additional Input Channel)로 통합하거나, 해당 맵의 요약 측정값(Summarized Measurement)을 학습된 특징 임베딩(Learned Feature Embedding)과 결합할 수 있다. 지역 평균화(Local Averaging)는 평균 풀링(Average Pooling)과 유사하며, 지역 최댓값 필터링(Local Maximum Filtering)은 최대 풀링(Max Pooling)과 유사하다. 그러나 통계 필터는 명시적으로 정의된 측정값(Explicitly Defined Measurement)을 제공하는 반면, 학습된 합성곱 표현(Learned Convolutional Representation)은 학습 데이터(Training Data)에 대한 최적화(Optimization)를 통해 특징 추출 동작(Feature Extraction Behavior)을 적응적으로 변화시킨다.

궁극적으로 지역 통계 필터(Local Statistical Filter)는 이웃 영역 기반 측정값(Neighborhood-based Measurement)이 원시 픽셀 분포(Raw Pixel Distribution)를 어떻게 공간적으로 구성되고 해석 가능한 특징 표현(Spatially Organized and Interpretable Feature Representation)으로 변환할 수 있는지를 보여준다. 통계적 추정(Statistical Estimation), 이웃 영역 선택(Neighborhood Selection), 비선형 처리(Nonlinear Processing), 다중 스케일 분석(Multi-scale Analysis), 계산 최적화(Computational Optimization)의 결합은 고전적 질감 분석(Classical Texture Analysis)과 하이브리드 컴퓨터 비전 아키텍처(Hybrid Computer Vision Architecture)를 위한 중요한 기반(Foundation)을 확립한다.

## 02.17 Entropy Mean Variance and Kurtosis

![](images/image19.png){width="7.268055555555556in" height="7.268055555555556in"}

엔트로피(Entropy), 평균(Mean), 분산(Variance), 첨도(Kurtosis)는 디지털 이미지(Digital Image)의 강도 분포(Intensity Distribution)를 특성화하는 데 사용되는 근본적인 통계적 측정값(Fundamental Statistical Measurement)이다. 이러한 기술자(Descriptor)는 픽셀 값의 집합(Collection of Pixel Values)을 밝기(Brightness), 변동성(Variability), 불확실성(Uncertainty), 극단적 편차(Extreme Deviation)의 존재를 설명하는 해석 가능한 수치적 특징(Interpretable Numerical Feature)으로 변환한다. 이러한 측정값은 고전적 질감 분석(Classical Texture Analysis), 이미지 분할(Image Segmentation), 수작업 특징 추출(Handcrafted Feature Extraction)을 위한 중요한 기반(Foundation)을 제공한다.

이미지의 통계적 해석(Statistical Interpretation)은 픽셀 강도(Pixel Intensity)를 기반 분포(Underlying Distribution)로부터 추출된 관측값(Observation)으로 간주하는 과정에서 시작된다. 회색조 이미지(Grayscale Image)의 경우 이러한 분포는 각각의 회색조 수준(Gray Level)의 발생 빈도(Frequency)를 기록하는 강도 히스토그램(Intensity Histogram)을 사용하여 표현될 수 있다. 전체 픽셀 개수(Total Number of Pixels)를 기준으로 히스토그램을 정규화(Normalization)하면 다양한 통계적 기술자(Statistical Descriptor)를 계산할 수 있는 경험적 확률 분포(Empirical Probability Distribution)가 생성된다.

평균(Mean)은 이미지 또는 선택된 공간적 영역(Selected Spatial Region) 내부에 존재하는 강도 값의 산술 평균(Arithmetic Average)을 나타낸다. 평균은 관측된 모든 픽셀 강도를 합산하고 그 결과를 관측값의 개수(Number of Observations)로 나눔으로써 계산된다. 대안적으로 정규화된 히스토그램(Normalized Histogram)에서 각각의 강도 수준(Intensity Level)에 대응하는 확률(Probability)을 곱하고, 전체 분포에 걸쳐 이러한 가중 값(Weighted Value)을 합산함으로써 평균을 계산할 수도 있다.

평균 강도(Mean Intensity)는 전체적인 이미지 밝기(Overall Image Brightness)에 대한 직접적인 측정값(Direct Measurement)을 제공하며, 조명(Illumination), 재료 반사율(Material Reflectance), 표면 외관(Surface Appearance)의 차이를 반영할 수 있다. 그러나 개별 픽셀 값의 변동성이나 공간적 배열(Spatial Arrangement)을 설명하지는 않는다. 상당히 서로 다른 질감(Texture)을 포함하는 두 이미지가 동일한 평균 강도(Identical Mean Intensity)를 가질 수 있으므로 평균은 복잡한 시각적 구조(Complex Visual Structure)를 설명하는 독립적인 기술자(Independent Descriptor)로서는 충분하지 않다.

분산(Variance)은 평균값으로부터 픽셀 강도가 벗어난 정도를 제곱한 값의 평균(Average Squared Deviation)을 측정한다. 분산은 강도 분포의 2차 중심 모멘트(Second Central Moment)를 나타내며, 강도 분산 정도(Intensity Dispersion)에 대한 정량적 설명(Quantitative Description)을 제공한다. 비교적 균일한 밝기(Uniform Brightness)를 포함하는 이미지는 일반적으로 낮은 분산(Low Variance)을 나타내는 반면, 뚜렷한 강도 변동(Pronounced Intensity Fluctuation), 강한 대비(Strong Contrast), 이질적인 표면 특성(Heterogeneous Surface Characteristic)을 포함하는 이미지는 더욱 높은 분산을 나타내는 경향이 있다.

분산의 계산(Calculation of Variance)은 관측된 픽셀이 완전한 모집단(Complete Population)으로 취급되는지 또는 더욱 광범위한 통계적 과정(Statistical Process)으로부터 추출된 표본(Sample)으로 취급되는지에 따라 달라진다. 모집단 분산(Population Variance)은 편차 제곱의 합(Sum of Squared Deviations)을 관측값의 개수로 나누는 반면, 전통적인 불편 표본 분산(Unbiased Sample Variance)은 관측값의 개수에서 1을 뺀 값으로 나눈다. 이미지 처리 응용 분야(Image Processing Application)에서는 정의된 영역 내부의 픽셀을 설명할 때 모집단 분산을 빈번하게 사용한다.

표준편차(Standard Deviation)는 분산과 밀접하게 관련되며, 분산의 음이 아닌 제곱근(Nonnegative Square Root)으로 계산된다. 분산이 강도 단위의 제곱(Squared Intensity Unit)으로 표현되는 반면, 표준편차는 이미지의 원래 강도 단위(Original Intensity Unit)를 유지한다. 이러한 특성은 지역적 대비(Local Contrast), 밝기 변동(Brightness Fluctuation), 센서 잡음(Sensor Noise), 비교적 동질적인 영역(Homogeneous Region)과 이질적인 영역(Heterogeneous Region) 사이의 차이를 평가할 때 표준편차를 더욱 쉽게 해석할 수 있도록 한다.

엔트로피(Entropy)는 정보 이론(Information Theory)에서 유래하며, 확률 분포와 관련된 불확실성을 측정한다. 고전적 컴퓨터 비전(Classical Computer Vision)에서는 정규화된 강도 히스토그램으로부터 섀넌 엔트로피(Shannon Entropy)를 빈번하게 계산한다. 0이 아닌 각각의 강도 확률(Nonzero Intensity Probability)에 해당 확률의 로그(Logarithm)를 곱하고, 이러한 곱의 합에 음의 부호를 적용하면 관측된 강도 분포의 다양성(Diversity)과 예측 불가능성(Unpredictability)을 설명하는 엔트로피 값(Entropy Value)이 생성된다.

엔트로피의 수치적 범위(Numerical Range)는 사용 가능한 강도 수준의 개수(Number of Available Intensity Levels)와 선택된 로그의 밑(Logarithmic Base)에 따라 달라진다. 밑이 2인 로그(Base-two Logarithm)가 사용되는 경우 엔트로피는 비트(Bit) 단위로 표현된다. 8비트 회색조 이미지(Eight-bit Grayscale Image)는 256개의 모든 강도 수준이 동일한 확률(Equal Probability)로 발생할 때 이론적으로 8비트의 최대 히스토그램 엔트로피(Maximum Histogram Entropy)를 달성할 수 있는 반면, 하나의 강도 값만을 포함하는 이미지는 0의 히스토그램 엔트로피를 가진다.

높은 히스토그램 엔트로피(High Histogram Entropy)는 일반적으로 강도 값이 비교적 균형 잡힌 확률(Balanced Probability)을 가지면서 여러 강도 수준에 걸쳐 분포한다는 것을 나타낸다. 낮은 엔트로피(Low Entropy)는 분포가 더욱 적은 수의 강도 수준에 집중되어 있음을 나타낸다. 그러나 무작위 센서 잡음(Random Sensor Noise)도 다양한 강도 분포(Diverse Intensity Distribution)를 생성하고 결과적으로 엔트로피를 증가시킬 수 있으므로 높은 엔트로피가 반드시 의미 있는 질감 복잡도(Meaningful Texture Complexity)를 나타내는 것은 아니다.

엔트로피는 강도 값 사이의 수치적 거리(Numerical Distance)가 아닌 확률적 불확실성(Probability Uncertainty)을 측정한다는 점에서 분산과 다르다. 두 개의 강도 분포는 상당히 서로 다른 분산을 나타내면서도 동일한 엔트로피 값(Identical Entropy Value)을 가질 수 있다. 예를 들어 동일한 확률을 가진 두 개의 인접한 강도 수준(Neighboring Intensity Level)은 동일한 확률을 가지면서 서로 멀리 떨어진 두 개의 강도 수준(Widely Separated Intensity Level)과 서로 다른 대비 특성(Contrast Characteristic)을 나타냄에도 불구하고 동일한 히스토그램 엔트로피를 생성한다.

첨도(Kurtosis)는 분포의 4차 표준화 중심 모멘트(Fourth Standardized Central Moment)로부터 도출되는 통계적 측정값이다. 첨도는 4차 중심 모멘트(Fourth Central Moment)를 분산의 제곱(Square of Variance)으로 나눔으로써 계산된다. 강도 편차(Intensity Deviation)가 4제곱되기 때문에 첨도는 평균으로부터 멀리 떨어진 관측값(Observation Located Far from the Mean)에 특히 민감하며, 이미지 영역 내부의 극단적인 강도 변화(Extreme Intensity Variation)에 대한 정보를 제공한다.

첨도를 보고할 때는 두 가지 일반적인 규약(Common Convention)이 사용된다. 피어슨 첨도(Pearson Kurtosis)는 정규 분포(Normal Distribution)에 이론적으로 3의 값을 할당하는 반면, 초과 첨도(Excess Kurtosis)는 피어슨 첨도 값에서 3을 빼 정규 분포에 0의 값을 할당한다. 서로 다른 소프트웨어 라이브러리(Software Library), 통계적 구현 방식(Statistical Implementation), 이미지 처리 파이프라인(Image Processing Pipeline)에 의해 생성된 질감 기술자(Texture Descriptor)를 비교할 때 일관된 규약(Consistent Convention)이 필수적이다.

높은 첨도(High Kurtosis)는 대부분의 관측값이 평균 주변에 집중되어 있더라도 분포 내부에 비교적 극단적인 강도 편차가 존재할 수 있음을 나타낸다. 낮은 첨도(Low Kurtosis)는 일반적으로 덜 두드러지는 표준화된 꼬리 특성(Standardized Tail Behavior)을 나타낸다. 첨도는 때때로 분포의 뾰족한 정도(Distribution Peakedness)를 측정하는 값으로 설명되지만, 수학적 정의(Mathematical Definition)는 극단적인 표준화 편차(Extreme Standardized Deviation)의 크기(Magnitude)와 발생 빈도에 더욱 직접적으로 관련된다.

첨도는 평균 또는 분산만으로 충분하게 표현되지 않는 지역화된 강도 이상 현상(Localized Intensity Anomaly)을 검출할 때 특히 유용할 수 있다. 대부분 균일한 표면(Predominantly Uniform Surface)이 소수의 비정상적으로 밝거나 어두운 픽셀(Unusually Bright or Dark Pixel)을 포함하는 경우 비교적 큰 첨도 값(Large Kurtosis Value)을 생성할 수 있다. 그럼에도 불구하고 이러한 응답은 실제 결함(Genuine Defect), 센서 인공물(Sensor Artifact), 무작위 잡음(Random Noise)으로부터 발생할 수 있으므로 응용 분야의 맥락(Application Context)에 따른 해석이 필요하다.

네 가지 통계적 기술자는 이미지 강도 분포에 대한 상호 보완적인 관점(Complementary Perspective)을 제공한다. 평균은 중심 강도 수준(Central Intensity Level)을 설명하고, 분산은 분산 정도(Dispersion)를 측정하며, 엔트로피는 확률적 불확실성을 특성화하고, 첨도는 극단적인 표준화 편차를 강조한다. 이러한 측정값을 특징 벡터(Feature Vector)로 결합하면 단일 측정값(Single Measurement)에만 의존하는 것보다 더욱 많은 정보를 포함하는 통계적 표현(Informative Statistical Representation)을 제공할 수 있다.

이러한 상호 보완적 특성(Complementary Characteristic)에도 불구하고 해당 기술자는 픽셀 강도 분포로부터 직접 계산되는 경우 일반적으로 1차 통계 특징(First-order Statistical Feature)으로 분류된다. 이러한 기술자는 인접 픽셀(Neighboring Pixel) 사이의 공간적 관계(Spatial Relationship)를 명시적으로 고려하지 않는다. 결과적으로 강도 히스토그램을 변경하지 않고 이미지의 픽셀을 재배열(Pixel Rearrangement)하면 평균, 분산, 히스토그램 엔트로피(Histogram Entropy), 첨도 값이 그대로 유지된다.

이러한 한계(Limitation)는 서로 다른 공간적 배열을 가지지만 유사한 강도 분포를 나타내는 질감을 구별할 때 특히 중요해진다. 체커보드 패턴(Checkerboard Pattern)과 동일한 개수의 밝은 픽셀 및 어두운 픽셀을 포함하도록 무작위로 재배열된 이미지(Randomly Rearranged Image)는 동일한 1차 통계량(Identical First-order Statistics)을 생성한다. 회색조 동시 발생 특징(Gray-level Co-occurrence Feature)과 같은 2차 기술자(Second-order Descriptor)는 근본적으로 서로 다른 공간적 구성(Spatial Organization)에 대한 추가적인 정보(Additional Information)를 제공할 수 있다.

지역 통계 분석(Local Statistical Analysis)은 공간적 이웃 영역(Spatial Neighborhood) 내부에서 평균, 분산, 엔트로피, 첨도를 계산함으로써 전역 측정값(Global Measurement)의 일부 한계를 해결한다. 슬라이딩 윈도우 구현(Sliding-window Implementation)은 각각의 통계적 특성이 이미지 전체에 걸쳐 어떻게 변화하는지를 설명하는 개별 특징 맵(Separate Feature Map)을 생성한다. 이러한 맵은 질감 변화(Texture Change), 강도 이상 현상(Intensity Anomaly), 구조적 경계(Structural Boundary)의 대략적인 위치(Approximate Location)를 보존한다.

지역 분석 윈도우(Local Analysis Window)의 크기는 공간 해상도(Spatial Resolution)와 통계적 신뢰성(Statistical Reliability) 모두에 영향을 미친다. 작은 윈도우(Small Window)는 미세한 구조적 변화(Fine Structural Change)를 검출할 수 있지만, 신뢰할 수 있는 엔트로피 및 첨도 추정(Entropy and Kurtosis Estimation)에 필요한 충분한 관측값을 포함하지 않을 수 있다. 큰 윈도우(Large Window)는 더욱 안정적인 분포(Stable Distribution)를 제공하는 반면, 작은 결함을 불분명하게 만들거나 상당히 서로 다른 강도 특성(Intensity Characteristic)을 포함하는 영역을 결합할 가능성이 있다.

히스토그램 양자화(Histogram Quantization)는 엔트로피와 히스토그램 기반 통계적 모멘트(Histogram-based Statistical Moment)를 계산할 때 중요한 고려 사항(Important Consideration)이다. 강도 구간(Intensity Bin)의 개수를 감소시키면 작은 이웃 영역을 분석할 때 확률 추정(Probability Estimation)을 향상시킬 수 있지만, 과도한 양자화(Excessive Quantization)는 의미 있는 강도 차이(Meaningful Intensity Difference)를 제거할 수 있다. 서로 다른 이미지와 데이터셋(Dataset)에 걸쳐 통계적 특징을 비교할 때 일관된 구간 정의(Consistent Bin Definition)와 강도 범위(Intensity Range)가 필요하다.

조명 변화(Illumination Change)는 네 가지 기술자에 서로 다른 방식으로 영향을 미친다. 일정한 강도 오프셋(Constant Intensity Offset)을 추가하면 평균이 변화하지만, 클리핑(Clipping)이 발생하지 않는다는 조건에서 이상적으로 분산과 첨도는 변화하지 않는다. 곱셈적 강도 스케일링(Multiplicative Intensity Scaling)은 평균과 분산을 변화시키는 반면, 표준화된 첨도(Standardized Kurtosis)는 0이 아닌 스케일링(Nonzero Scaling)에서 변화하지 않는다. 양자화(Quantization), 클리핑, 히스토그램 구간화(Histogram Binning)가 관측된 확률을 변경하는 경우 히스토그램 엔트로피도 변화할 수 있다.

잡음 민감도(Noise Sensitivity)는 통계적 특징 추출(Statistical Feature Extraction)에서 또 다른 중요한 고려 사항을 나타낸다. 무작위 강도 변동(Random Intensity Fluctuation)은 분산과 히스토그램 엔트로피를 증가시킬 수 있는 반면, 고립된 극단적 관측값(Isolated Extreme Observation)은 첨도에 상당한 영향을 미칠 수 있다. 잡음 감소(Noise Reduction)와 조명 보정(Illumination Correction)을 포함하는 적절한 이미지 전처리(Image Preprocessing)는 특징 신뢰성(Feature Reliability)을 향상시킬 수 있지만, 과도한 전처리(Excessive Preprocessing)는 의미 있는 질감 정보를 제거하고 결함 민감도(Defect Sensitivity)를 감소시킬 수 있다.

수치적 안정성(Numerical Stability)은 고차 통계적 모멘트(Higher-order Statistical Moment)를 계산할 때 특히 중요하다. 균일 영역(Uniform Region)은 0의 분산을 가지므로 표준화된 첨도가 수학적으로 정의되지 않는다(Mathematically Undefined). 거의 균일한 영역(Nearly Uniform Region)에서도 분모(Denominator)가 매우 작아지기 때문에 불안정한 추정값(Unstable Estimate)이 생성될 수 있다. 실제 구현(Practical Implementation)에서는 일관된 수치적 보호 조치(Numerical Safeguard)를 확립하고, 정의되지 않거나 신뢰할 수 없는 측정값(Undefined or Unreliable Measurement)을 처리하는 방식을 명시적으로 정의해야 한다.

계산 최적화(Computational Optimization)는 대규모 이미지(Large Image)로부터 지역 통계적 기술자를 효율적으로 추출할 수 있도록 한다. 적분 이미지(Integral Image)는 이웃 영역 합계(Neighborhood Sum)와 강도 제곱의 합계(Squared-intensity Sum)를 통해 지역 평균(Local Mean)과 지역 분산(Local Variance)의 계산을 가속화할 수 있다. 슬라이딩 히스토그램(Sliding Histogram)은 엔트로피 추정 과정에서 중복 연산(Redundant Operation)을 감소시킬 수 있으며, 신중하게 구현된 모멘트 계산(Moment Calculation)은 각각의 이웃 영역 내부에 존재하는 모든 픽셀을 반복적으로 처리하지 않고도 효율적인 첨도 추출(Kurtosis Extraction)을 지원한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 이러한 통계적 기술자는 표면 품질 평가(Surface Quality Assessment), 재료 식별(Material Identification), 오염 검출(Contamination Detection), 제조 결함 인식(Manufacturing Defect Recognition)을 지원할 수 있다. 평균 강도는 밝기 변화를 나타낼 수 있으며, 분산은 증가된 표면 불규칙성(Surface Irregularity)을 드러낼 수 있다. 엔트로피는 강도 다양성(Intensity Diversity)의 변화를 특성화할 수 있으며, 첨도는 지역화된 이상 현상(Localized Anomaly)과 관련된 비정상적인 강도 편차(Unusual Intensity Deviation)를 강조할 수 있다.

통계적 특징 벡터(Statistical Feature Vector)는 서포트 벡터 머신(Support Vector Machine, SVM), 랜덤 포레스트(Random Forest), 로지스틱 회귀(Logistic Regression)와 같은 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)에 입력될 수 있다. 평균, 분산, 엔트로피, 첨도는 서로 다른 수치적 범위와 통계적 해석(Statistical Interpretation)을 가지므로 특징 표준화(Feature Standardization)가 빈번하게 필요하다. 정규화 매개변수(Normalization Parameter)는 학습 데이터(Training Data)로부터 추정되어야 하며, 검증(Validation)과 배포(Deployment) 과정에서 일관되게 적용되어야 한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 통계적 특징 맵(Statistical Feature Map)을 추가적인 입력 채널(Additional Input Channel)로 통합하거나 지역적 통계 측정값(Regional Statistical Measurement)을 학습된 특징 임베딩(Learned Feature Embedding)과 결합할 수 있다. 이러한 하이브리드 아키텍처(Hybrid Architecture)는 딥러닝(Deep Learning)의 적응적 표현 능력(Adaptive Representation Capability)을 유지하면서 강도 분포에 대한 명시적인 정보(Explicit Information)를 도입한다. 이러한 아키텍처의 효과(Effectiveness)는 원시 이미지(Raw Image) 또는 학습된 특징(Learned Feature)만을 사용하는 모델과의 통제된 비교(Controlled Comparison)를 통해 평가되어야 한다.

궁극적으로 엔트로피(Entropy), 평균(Mean), 분산(Variance), 첨도(Kurtosis)는 근본적인 통계적 원리(Fundamental Statistical Principle)가 원시 이미지 강도(Raw Image Intensity)를 어떻게 해석 가능한 수치적 표현(Interpretable Numerical Representation)으로 변환할 수 있는지를 보여준다. 밝기, 분산 정도, 불확실성, 극단적 편차에 대한 이러한 상호 보완적 설명(Complementary Description)은 지역 통계 필터링(Local Statistical Filtering), 고전적 질감 분석(Classical Texture Analysis), 수작업 기술자(Handcrafted Descriptor)와 현대 합성곱 특징 학습(Modern Convolutional Feature Learning)의 통합(Integration)을 위한 체계적인 기반(Systematic Foundation)을 확립한다.

## 02.18 Gabor Filters and Filter Banks [w/Code]

![](images/image20.png){width="7.268055555555556in" height="7.268055555555556in"}

가보르 필터(Gabor Filter)는 디지털 이미지(Digital Image) 내부의 지역화된 공간 주파수(Localized Spatial Frequency)와 방향 특성(Orientation Characteristic)을 분석하도록 설계된 고전적 이미지 처리 연산자(Classical Image Processing Operator)이다. 사인파 진동(Sinusoidal Oscillation)과 가우시안 포락선(Gaussian Envelope)을 결합함으로써 이러한 필터는 공간 영역(Spatial Domain)과 주파수 영역(Frequency Domain)에서 동시에 지역화(Localization)를 제공한다. 이러한 필터 응답(Filter Response)은 방향성 구조(Directional Structure), 반복적 패턴(Repetitive Pattern), 표면 질감(Surface Texture), 지역화된 강도 변화(Localized Intensity Variation)를 특성화하는 데 특히 유용하다.

가보르 필터링(Gabor Filtering)의 수학적 기반(Mathematical Foundation)은 1946년 데니스 가보르(Dennis Gabor)의 정보 이론(Information Theory)과 시간-주파수 분석(Time-frequency Analysis)에 관한 연구에서 유래한다. 초기 수학적 정식화(Original Formulation)는 지역화된 진동 함수(Localized Oscillatory Function)를 통한 신호 표현(Signal Representation)을 연구하였다. 이후 2차원 이미지 처리(Two-dimensional Image Processing)로의 확장은 가보르 필터를 컴퓨터 비전(Computer Vision), 질감 인식(Texture Recognition), 생물학적 시각 모델링(Biological Vision Modeling), 공간적 특징 추출(Spatial Feature Extraction)을 위한 중요한 도구로 확립하였다.

2차원 가보르 필터(Two-dimensional Gabor Filter)는 가우시안 포락선에 의해 변조된 사인파 반송파(Sinusoidal Carrier)로 구성된다. 사인파 구성 요소(Sinusoidal Component)는 선호 공간 주파수(Preferred Spatial Frequency)와 방향(Orientation)을 결정하는 반면, 가우시안 구성 요소(Gaussian Component)는 필터 응답을 지역화된 공간 영역(Localized Spatial Region)으로 제한한다. 이러한 결합은 이미지 전체에 대한 주파수 분석(Frequency Analysis)을 요구하지 않으면서 특정 진동 패턴(Specific Oscillatory Pattern)을 검출할 수 있도록 한다.

가보르 필터의 주요 매개변수(Principal Parameter)에는 파장(Wavelength), 방향(Orientation), 위상 오프셋(Phase Offset), 가우시안 표준편차(Gaussian Standard Deviation), 공간 종횡비(Spatial Aspect Ratio)가 포함된다. 각각의 매개변수는 결과적인 합성곱 커널(Convolutional Kernel)의 서로 다른 특성을 제어한다. 이러한 매개변수를 조정함으로써 엔지니어는 서로 다른 공간적 크기(Spatial Dimension), 방향성 배열(Directional Arrangement), 강도 전이 특성(Intensity Transition Characteristic)을 가진 구조에 선택적으로 응답하는 필터를 구성할 수 있다.

파장(Wavelength)은 사인파 반송파의 공간적 주기(Spatial Period)를 결정하며, 선호 공간 주파수와 반비례 관계(Inverse Relationship)를 가진다. 짧은 파장(Short Wavelength)은 좁은 간격으로 발생하는 강도 변화(Closely Spaced Intensity Variation)와 미세한 질감 구조(Fine Texture Structure)를 강조하는 반면, 긴 파장(Long Wavelength)은 더욱 넓은 반복적 패턴에 응답한다. 따라서 서로 다른 특징적 공간 스케일(Characteristic Spatial Scale)의 질감을 포함하는 이미지를 분석할 때 적절한 파장을 선택하는 것이 필수적이다.

방향 매개변수(Orientation Parameter)는 이미지 평면(Image Plane) 내부에서 사인파 반송파가 변화하는 방향을 결정한다. 가보르 함수(Gabor Function)의 좌표계(Coordinate System)를 회전(Rotation)시키면 필터가 서로 다르게 정렬된 구조(Differently Aligned Structure)에 선택적으로 응답할 수 있다. 시각적으로 나타나는 줄무늬의 방향(Stripe Orientation)은 반송파의 주파수 방향(Frequency Direction)과 수직이므로 필터 응답을 해석할 때 일관된 방향 규약(Orientation Convention)이 중요하다.

위상 오프셋(Phase Offset)은 가우시안 포락선 내부에서 사인파 진동의 상대적 위치(Relative Position)를 제어한다. 위상이 0인 코사인 기반 반송파(Cosine-based Carrier)는 짝대칭 필터(Even-symmetric Filter)를 생성하는 반면, 사인 기반 반송파(Sine-based Carrier)는 홀대칭 필터(Odd-symmetric Filter)를 생성한다. 이러한 상호 보완적 구성(Complementary Configuration)은 지역화된 강도 구조에 서로 다르게 응답하며, 대칭적 패턴(Symmetric Pattern), 선 형태의 특징(Line-like Feature), 방향성 강도 전이(Directional Intensity Transition)에 대한 정보를 제공한다.

가우시안 표준편차(Gaussian Standard Deviation)는 필터 포락선(Filter Envelope)의 공간적 범위(Spatial Extent)를 결정하며 주파수 대역폭(Frequency Bandwidth)에 영향을 미친다. 큰 표준편차(Larger Standard Deviation)는 더욱 넓은 공간적 적용 범위(Spatial Coverage)와 더욱 좁은 주파수 선택성(Frequency Selectivity)을 제공하는 반면, 작은 표준편차(Smaller Standard Deviation)는 주파수 정밀도(Frequency Precision)를 희생하여 공간적 지역화(Spatial Localization)를 향상시킨다. 이러한 관계는 지역화된 신호 분석(Localized Signal Analysis)에서 공간 해상도(Spatial Resolution)와 주파수 해상도(Frequency Resolution) 사이의 근본적인 상충 관계(Trade-off)를 반영한다.

공간 종횡비(Spatial Aspect Ratio)는 가우시안 포락선의 주축(Principal Axis)을 따른 상대적 폭(Relative Width)을 제어한다. 종횡비가 1인 경우 등방성 가우시안 포락선(Isotropic Gaussian Envelope)이 생성되는 반면, 다른 값은 길게 늘어나거나 압축된 공간적 지지 영역(Elongated or Compressed Spatial Support)을 생성한다. 이러한 매개변수를 조정하면 필터의 방향 선택성(Directional Selectivity)이 변화하며, 필터의 공간적 구조가 길게 연장된 경계(Elongated Edge), 섬유(Fiber), 긁힘(Scratch), 반복적 표면 패턴(Repetitive Surface Pattern)에 더욱 적합하게 구성될 수 있다.

가보르 필터는 실수값 함수(Real-valued Function) 또는 복소수값 함수(Complex-valued Function)를 사용하여 표현될 수 있다. 실수값 필터(Real-valued Filter)는 일반적으로 코사인 또는 사인 반송파를 사용하는 반면, 복소수값 필터(Complex-valued Filter)는 두 구성 요소를 통합된 표현(Unified Representation)으로 결합한다. 실수부(Real Component)와 허수부(Imaginary Component)는 직교 위상 쌍(Quadrature Pair)을 형성하며, 이를 통해 지역화된 진동 구조(Localized Oscillatory Structure)를 진폭(Amplitude)과 위상(Phase) 특성에 기반하여 분석할 수 있다.

이미지가 복소수 가보르 필터(Complex Gabor Filter)를 사용하여 처리되는 경우 결과적인 응답은 실수부와 허수부를 포함한다. 응답 크기(Response Magnitude)는 두 구성 요소의 제곱합(Sum of Squares)에 대한 제곱근(Square Root)으로 계산된다. 이러한 크기는 선호 공간 주파수와 방향의 강도에 대한 비교적 위상에 둔감한 측정값(Phase-insensitive Measurement)을 제공하는 반면, 응답 위상(Response Phase)은 지역적 구조 정렬(Local Structural Alignment)에 대한 정보를 보존한다.

이미지에 가보르 필터를 적용하는 과정은 이미지와 이산화된 가보르 커널(Discretized Gabor Kernel) 사이의 합성곱(Convolution)을 포함한다. 각각의 출력값(Output Value)은 지역적 이미지 이웃 영역(Local Image Neighborhood)이 필터의 공간적 특성(Spatial Characteristic)과 일치하는 정도를 나타낸다. 이웃 영역이 필터의 선호 방향과 공간 주파수에 일치하는 구조를 포함하는 경우 강한 응답(Strong Response)이 발생하는 반면, 일치하지 않는 구조(Mismatched Structure)는 일반적으로 더욱 약한 응답(Weaker Response)을 생성한다.

단일 가보르 필터(Single Gabor Filter)는 이미지 내부에 포함된 공간 주파수 및 방향 정보(Spatial Frequency and Orientation Information)의 제한된 부분만을 포착한다. 따라서 실제 컴퓨터 비전 시스템(Practical Computer Vision System)은 서로 다른 매개변수 조합(Parameter Combination)으로 구성된 여러 필터의 집합인 가보르 필터 뱅크(Gabor Filter Bank)를 빈번하게 사용한다. 각각의 필터는 상호 보완적인 응답(Complementary Response)을 제공하며, 이러한 응답은 전체적으로 이미지 질감(Image Texture)과 지역적 구조 구성(Local Structural Composition)에 대한 더욱 풍부한 표현(Richer Representation)을 생성한다.

일반적인 가보르 필터 뱅크(Typical Gabor Filter Bank)는 여러 파장과 방향을 선택하고 각각의 조합에 대한 필터를 생성함으로써 구성된다. 예를 들어 4개의 공간 스케일(Spatial Scale)과 6개의 방향을 결합하면 24개의 서로 다른 필터 구성(Filter Configuration)이 생성된다. 실수부와 허수부를 모두 독립적으로 유지하는 경우 응답 채널(Response Channel)의 개수도 그에 따라 증가하지만, 크기 기반 표현(Magnitude-based Representation)은 각각의 직교 위상 쌍을 단일 채널(Single Channel)로 통합할 수 있다.

방향 간격(Orientation Interval)의 선택은 필터 뱅크의 각도 해상도(Angular Resolution)를 결정한다. 좁은 간격으로 배치된 방향(Closely Spaced Orientation)은 더욱 상세한 방향성 정보(Directional Information)를 제공하지만 계산 요구량(Computational Requirement)과 특징 중복성(Feature Redundancy)을 증가시킨다. 넓은 방향 간격(Wider Orientation Interval)은 필터의 개수를 감소시키는 반면, 중간 구조 방향(Intermediate Structural Direction)을 놓칠 가능성이 있다. 적절한 각도 표본 추출(Angular Sampling)은 대상 질감(Target Texture)의 방향성 복잡도(Directional Complexity)와 응용 분야 요구 사항(Application Requirement)에 의존한다.

공간 주파수의 선택 역시 분석 대상 구조의 특징적 크기(Characteristic Dimension)를 반영해야 한다. 로그 간격으로 배치된 주파수(Logarithmically Spaced Frequency)는 여러 공간 스케일에 걸쳐 비교적 균형 잡힌 적용 범위(Balanced Coverage)를 제공하기 때문에 빈번하게 사용된다. 가우시안 포락선 크기(Gaussian Envelope Size)를 파장과 연계하여 조정하면 필터 뱅크 전체에서 비교 가능한 상대적 주파수 대역폭(Relative Frequency Bandwidth)과 일관된 응답 특성(Consistent Response Characteristic)을 유지하는 데 도움이 된다.

가보르 필터 응답은 후속 질감 분석(Texture Analysis) 이전에 지역적 에너지 측정값(Local Energy Measurement)으로 변환되는 경우가 많다. 응답 크기의 제곱(Squared Response Magnitude) 또는 응답의 절댓값(Absolute Response Value)을 공간적 이웃 영역(Spatial Neighborhood) 내부에서 집계(Aggregation)함으로써 특정 주파수 및 방향 구성 요소(Frequency and Orientation Component)의 지역적 강도를 특성화할 수 있다. 이러한 집계는 질감 구조의 지역적 분포(Regional Distribution)에 대한 정보를 보존하면서 작은 위치 변화(Small Positional Change)에 대한 민감도(Sensitivity)를 감소시킨다.

전역 가보르 기술자(Global Gabor Descriptor)는 개별 필터 응답 맵(Filter Response Map)의 통계적 요약값(Statistical Summary)을 계산함으로써 구성될 수 있다. 일반적인 측정값에는 평균 크기(Mean Magnitude), 표준편차(Standard Deviation), 분산(Variance), 평균 에너지(Average Energy)가 포함된다. 여러 스케일과 방향에 걸쳐 이러한 측정값을 결합하면 질감 분류(Texture Classification), 재료 인식(Material Recognition), 이미지 검색(Image Retrieval), 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)에 적합한 고정 길이 특징 벡터(Fixed-length Feature Vector)가 생성된다.

지역 가보르 특징 맵(Local Gabor Feature Map)은 전역 통계적 집계(Global Statistical Aggregation) 과정에서 손실될 수 있는 공간적 정보(Spatial Information)를 보존한다. 이미지의 각각의 위치(Image Location)는 전체 필터 뱅크로부터 획득된 응답을 포함하는 다차원 벡터(Multidimensional Vector)로 표현될 수 있다. 이러한 벡터는 방향별 특성(Orientation-specific Characteristic)과 주파수별 특성(Frequency-specific Characteristic)이 이미지 전체에 걸쳐 어떻게 변화하는지를 설명함으로써 질감 분할(Texture Segmentation), 경계 검출(Boundary Detection), 지역화된 결함 식별(Localized Defect Identification)을 지원한다.

가보르 필터는 구조적 특성(Structural Characteristic)이 공간적 방향에 의존하는 비등방성 질감(Anisotropic Texture)을 분석하는 데 특히 효과적이다. 대표적인 사례에는 정렬된 섬유(Aligned Fiber), 직조 직물(Woven Fabric), 기계 가공 흔적(Machining Mark), 반복적인 표면 홈(Repetitive Surface Groove)이 포함된다. 여러 방향에 걸쳐 응답 강도(Response Strength)를 비교하면 지배적인 방향성 패턴(Dominant Directional Pattern)을 확인할 수 있으며, 서로 다른 주파수에 대한 측정값은 반복적 구조의 특징적 간격(Characteristic Spacing)에 대한 정보를 제공한다.

방향 강건성(Orientation Robustness)은 여러 방향에 걸쳐 가보르 응답(Gabor Response)을 집계하거나 추정된 지배적 방향(Estimated Dominant Orientation)에 특징 표현(Feature Representation)을 정렬함으로써 향상될 수 있다. 그러나 이러한 절차는 유용한 방향성 정보를 제거할 수 있으며, 완전한 회전 불변성(Complete Rotation Invariance)을 자동으로 보장하지는 않는다. 방향 민감도(Orientation Sensitivity)와 강건성(Robustness) 사이의 적절한 균형은 객체 정렬(Object Alignment) 자체가 인식 작업(Recognition Task)과 관련되는지에 따라 달라진다.

가보르 필터와 생물학적 시각(Biological Vision) 사이의 관계는 컴퓨터 비전 연구(Computer Vision Research)에서 가보르 필터의 중요성을 높이는 데 상당히 기여하였다. 일차 시각 피질(Primary Visual Cortex)에 존재하는 일부 단순 세포(Simple Cell)의 수용장(Receptive Field)은 가보르 유사 함수(Gabor-like Function)를 사용하여 근사화(Approximation)할 수 있는 방향 선택적 응답(Orientation-selective Response)과 공간 주파수 선택적 응답(Spatial Frequency-selective Response)을 나타낸다. 이러한 유사성(Similarity)은 일부 초기 시각 처리 메커니즘(Early Visual Processing Mechanism)에 대한 유용한 수학적 모델(Mathematical Model)을 제공한다.

소벨 연산자(Sobel Operator) 및 샤르 연산자(Scharr Operator)와 같은 전통적인 경계 검출기(Conventional Edge Detector)와 비교할 때 가보르 필터는 공간 주파수 선택성(Spatial Frequency Selectivity)과 방향성 대역폭(Directional Bandwidth)에 대한 더욱 명시적인 제어(Explicit Control)를 제공한다. 로스 질감 에너지 필터(Laws Texture Energy Filter)와 비교할 때 가보르 필터 뱅크는 여러 스케일과 방향에 걸쳐 진동 구조(Oscillatory Structure)에 대한 더욱 체계적인 매개변수화(Systematic Parameterization)를 제공한다. 이러한 특성은 가보르 필터링을 구조화되고 반복적인 질감 분석(Structured and Repetitive Texture Analysis)에 특히 적합하게 만든다.

실제 구현(Practical Implementation)에서는 커널 크기(Kernel Size), 계수 정규화(Coefficient Normalization), 경계 처리(Boundary Handling)를 신중하게 고려해야 한다. 이산 커널(Discrete Kernel)은 과도한 계산 오버헤드(Computational Overhead)를 발생시키지 않으면서 가우시안 포락선에 대한 충분한 공간적 지지 영역(Sufficient Spatial Support)을 제공해야 한다. 커널 평균(Kernel Mean)을 제거하면 일정한 강도 영역(Constant Intensity Region)에 대한 응답을 억제할 수 있으며, 적절한 계수 정규화는 서로 다른 공간 스케일을 가진 필터 사이의 비교 가능성(Comparability)을 향상시킨다.

가보르 필터링의 계산 비용(Computational Cost)은 필터 구성의 개수(Number of Filter Configurations), 커널 크기(Kernel Dimension), 입력 이미지 해상도(Input Image Resolution)에 따라 증가한다. 직접 공간 합성곱(Direct Spatial Convolution)은 비교적 작은 커널에 적합한 경우가 많으며, 주파수 영역 합성곱(Frequency-domain Convolution)은 더욱 큰 커널에서 유리할 수 있다. 병렬 처리(Parallel Processing), GPU 가속(GPU Acceleration), 선택적 필터 뱅크 설계(Selective Filter Bank Design)는 실시간 컴퓨터 비전 응용 분야(Real-time Computer Vision Application)의 효율성을 더욱 향상시킬 수 있다.

OpenCV와 scikit-image 같은 컴퓨터 비전 라이브러리(Computer Vision Library)는 가보르 필터를 구성하고 적용하기 위한 실용적인 도구(Practical Tool)를 제공한다. OpenCV는 구성 가능한 실수값 가보르 커널(Configurable Real-valued Gabor Kernel)을 지원하는 반면, scikit-image는 실수 및 허수 필터 응답(Real and Imaginary Filter Response)을 획득하기 위한 함수를 제공한다. 서로 다른 구현 방식을 비교하거나 실험 결과(Experimental Result)를 재현할 때는 주파수 정의(Frequency Definition), 방향 규약(Orientation Convention), 정규화(Normalization), 경계 처리(Boundary Processing)의 차이를 고려해야 한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 가보르 필터 뱅크는 직물 검사(Fabric Inspection), 표면 품질 평가(Surface Quality Assessment), 재료 식별(Material Identification), 부식 분석(Corrosion Analysis), 제조 결함 검출(Manufacturing Defect Detection)을 지원할 수 있다. 결함(Defect)은 정상적인 방향성 구조(Normal Directional Structure)를 방해하거나 예상하지 못한 공간 주파수 구성 요소(Unexpected Spatial Frequency Component)를 도입하여 필터 응답에서 측정 가능한 변화(Measurable Change)를 생성할 수 있다. 신뢰할 수 있는 배포(Reliable Deployment)를 위해서는 대표성 있는 기준 질감(Representative Reference Texture), 통제된 영상 획득 조건(Controlled Imaging Condition), 적절한 매개변수 선택(Appropriate Parameter Selection)이 필요하다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 방향성 경계(Oriented Edge) 또는 가보르 유사 패턴(Gabor-like Pattern)과 유사한 초기 계층 필터(Early-layer Filter)를 빈번하게 학습하지만, 정확한 필터 구조는 학습 데이터(Training Data)와 최적화 과정(Optimization Process)에 의존한다. 고정 가보르 필터(Fixed Gabor Filter)는 추가적인 입력 채널(Additional Input Channel), 전처리 연산자(Preprocessing Operator), 초기화 패턴(Initialization Pattern)으로서 하이브리드 아키텍처(Hybrid Architecture)에 통합될 수도 있다. 이러한 접근 방식은 학습된 시각적 표현(Learned Visual Representation)에 명시적인 공간 주파수 및 방향 정보를 도입한다.

궁극적으로 가보르 필터(Gabor Filter)와 필터 뱅크(Filter Bank)는 지역화된 진동 함수(Localized Oscillatory Function)가 원시 이미지 강도(Raw Image Intensity)를 공간 주파수, 방향, 질감에 대한 구조화된 표현(Structured Representation)으로 어떻게 변환할 수 있는지를 보여준다. 가우시안 지역화(Gaussian Localization), 사인파 변조(Sinusoidal Modulation), 합성곱(Convolution), 다중 스케일 분석(Multi-scale Analysis), 통계적 집계(Statistical Aggregation)의 결합은 고전적 컴퓨터 비전(Classical Computer Vision)을 위한 중요한 기반(Foundation)을 확립하며, 현대 합성곱 특징 학습(Modern Convolutional Feature Learning)과의 개념적 연결 관계(Conceptual Connection)를 제공한다.

## 02.19 Gabor Scale and Orientation Analysis

![](images/image21.png){width="7.268055555555556in" height="7.268055555555556in"}

가보르 스케일 및 방향 분석(Gabor Scale and Orientation Analysis)은 공간적 크기(Spatial Dimension)와 방향성 특성(Directional Property)에 따라 이미지 구조(Image Structure)를 특성화하는 고전적 컴퓨터 비전 기법(Classical Computer Vision Technique)이다. 서로 다른 공간 주파수(Spatial Frequency)와 방향(Orientation)으로 구성된 가보르 필터(Gabor Filter)를 적용함으로써 이미지를 미세한 세부 정보(Fine Detail), 반복적 패턴(Repetitive Pattern), 지배적 방향(Dominant Direction), 더욱 넓은 질감 구성(Broader Texture Organization)을 드러내는 상호 보완적 응답 맵(Complementary Response Map)으로 분해할 수 있다.

가보르 필터링(Gabor Filtering)에서 스케일(Scale)의 개념은 사인파 반송파(Sinusoidal Carrier)의 파장(Wavelength) 및 가우시안 포락선(Gaussian Envelope)의 공간적 범위(Spatial Extent)와 밀접하게 관련된다. 짧은 파장(Short Wavelength)은 빠르게 변화하는 강도 패턴(Rapidly Changing Intensity Pattern)을 강조하는 반면, 긴 파장(Long Wavelength)은 더욱 넓은 간격으로 배치된 구조에 응답한다. 가우시안 포락선은 이러한 진동 패턴(Oscillatory Pattern)이 분석되는 이웃 영역(Neighborhood)을 결정하며, 공간적 지역화(Spatial Localization)와 주파수 선택성(Frequency Selectivity) 모두에 영향을 미친다.

공간 주파수(Spatial Frequency)는 지정된 공간적 거리(Spatial Distance) 내부에서 발생하는 강도 진동(Intensity Oscillation)의 횟수를 설명한다. 디지털 이미지(Digital Image)에서 공간 주파수는 일반적으로 픽셀당 주기(Cycles per Pixel)로 표현되며 파장과 반비례 관계(Inverse Relationship)를 가진다. 고주파 가보르 필터(High-frequency Gabor Filter)는 미세한 질감 구성 요소(Fine Texture Component)와 좁은 간격으로 배치된 구조(Closely Spaced Structure)에 응답하는 반면, 저주파 필터(Low-frequency Filter)는 더욱 넓은 강도 변화(Broader Intensity Variation)와 더욱 큰 반복적 패턴을 강조한다.

다중 스케일 가보르 분석(Multi-scale Gabor Analysis)은 여러 특징적 공간 주파수(Characteristic Spatial Frequency)를 포괄하는 필터를 구성하는 과정을 포함한다. 단일 파장(Single Wavelength)에 의존하는 대신, 이러한 분석은 점진적으로 서로 다른 공간 스케일(Spatial Scale)에서 이미지 구조를 조사한다. 이러한 접근 방식은 더욱 넓은 기계 가공 흔적(Machining Mark)이나 반복적 재료 구조(Repetitive Material Structure) 위에 미세한 표면 거칠기(Fine Surface Roughness)가 중첩된 경우와 같이 이미지가 여러 질감 구성 요소(Multiple Texture Component)를 포함할 때 특히 유용하다.

파장의 선택(Selection of Wavelength)은 가보르 필터 뱅크(Gabor Filter Bank)에 의해 효과적으로 표현될 수 있는 공간적 구조(Spatial Structure)의 범위를 결정한다. 로그 간격으로 배치된 파장(Logarithmically Spaced Wavelength)은 서로 다른 공간 스케일에 걸쳐 체계적인 적용 범위(Systematic Coverage)를 제공하기 때문에 빈번하게 사용된다. 예를 들어 4픽셀, 8픽셀, 16픽셀, 32픽셀의 파장은 일관된 곱셈적 증가(Multiplicative Progression)를 통해 점진적으로 더욱 큰 공간적 패턴(Spatial Pattern)을 표현한다.

다중 스케일 가보르 필터 뱅크를 구성할 때 가우시안 표준편차(Gaussian Standard Deviation)는 일반적으로 파장과 연계하여 조정되어야 한다. 이러한 매개변수(Parameter) 사이에서 일관된 비율(Consistent Ratio)을 유지하면 서로 다른 스케일에 걸쳐 비교 가능한 상대적 주파수 대역폭(Relative Frequency Bandwidth)을 보존하는 데 도움이 된다. 이러한 조정이 이루어지지 않으면 개별 필터가 상당히 서로 다른 주파수 선택성을 나타낼 수 있으며, 결과적으로 필터 응답(Filter Response)을 비교하고 해석하기가 더욱 어려워진다.

방향 분석(Orientation Analysis)은 이미지 내부에서 강도 구조(Intensity Structure)의 방향성 배열(Directional Arrangement)을 조사한다. 가보르 필터는 사인파 반송파가 지정된 방향을 따라 변화하도록 좌표계(Coordinate System)를 회전(Rotation)시킴으로써 방향 선택성(Orientation Selectivity)을 구현한다. 지역적 이미지 구조(Local Image Structure)가 필터의 선호 방향(Preferred Direction)과 선호 주파수(Preferred Frequency)에 일치하는 공간 주파수 구성 요소(Spatial Frequency Component)를 포함하는 경우 결과적인 응답은 더욱 강해진다.

사인파 반송파의 방향(Orientation of Sinusoidal Carrier)과 시각적으로 나타나는 구조적 패턴(Visible Structural Pattern)의 방향 사이에는 중요한 차이점이 존재한다. 반송파는 등위상선(Constant-phase Line)에 수직인 방향을 따라 변화하는 반면, 반복적인 줄무늬(Repetitive Stripe)는 이러한 선을 따라 연장된다. 따라서 가보르 응답(Gabor Response)을 경계(Edge), 섬유(Fiber), 홈(Groove)의 방향으로 해석하려면 필터 구성(Filter Construction) 과정에서 사용된 방향 규약(Orientation Convention)을 신중하게 고려해야 한다.

방향 표본 추출(Orientation Sampling)은 가보르 필터 뱅크가 서로 다른 방향성 구조(Directional Structure)를 얼마나 충분하게 포괄하는지를 결정한다. 많은 질감 분석 응용 분야(Texture Analysis Application)에서 방향은 마지막 끝점(Final Endpoint)을 제외하고 0도에서 180도 사이에 균일하게 분포된다. 서로 반대되는 주파수 방향(Opposite Frequency Direction)이 동등한 구조적 축(Equivalent Structural Axis)을 나타내기 때문에 이러한 범위는 응답 크기(Response Magnitude)를 사용하는 무방향성 방향 분석(Undirected Orientation Analysis)에 충분하다.

6개의 방향을 포함하는 필터 뱅크는 30도의 각도 간격(Angular Interval)을 사용할 수 있으며, 8개의 방향을 포함하는 필터 뱅크는 22.5도의 간격을 사용할 수 있다. 방향의 개수(Number of Orientations)를 증가시키면 방향성 표본 추출(Directional Sampling)이 향상되지만 계산 요구량(Computational Requirement)도 증가한다. 인접한 방향(Neighboring Direction)을 실제로 구별할 수 있는 능력은 개별 필터(Individual Filter)의 각도 대역폭(Angular Bandwidth)에도 의존한다.

스케일 및 방향 매개변수(Scale and Orientation Parameter)는 일반적으로 2차원 매개변수 격자(Two-dimensional Parameter Grid)를 구성하기 위해 결합된다. 각각의 조합(Combination)은 특정 선호 공간 주파수와 방향을 가진 개별 가보르 필터를 정의한다. 따라서 5개의 스케일과 8개의 방향을 포함하는 필터 뱅크는 40개의 필터 구성(Filter Configuration)을 생성하며, 각각의 필터는 이미지 구조의 공간적 구성(Spatial Organization)에 대한 상호 보완적 정보(Complementary Information)를 제공한다.

복소수값 가보르 필터(Complex-valued Gabor Filter)는 실수 응답(Real Response)과 허수 응답(Imaginary Response)을 모두 제공하기 때문에 스케일 및 방향 분석에서 특히 유용하다. 이러한 응답을 크기 측정값(Magnitude Measurement)으로 결합하면 반복적 패턴의 지역적 위상(Local Phase)에 대한 민감도(Sensitivity)가 감소한다. 이러한 특성은 유사한 공간 주파수와 방향을 가진 구조가 정확한 공간적 정렬(Spatial Alignment)에서 어느 정도 차이를 나타내더라도 비교 가능한 응답 강도(Comparable Response Strength)를 생성할 수 있도록 한다.

결과적인 가보르 응답 맵(Gabor Response Map)은 공간 좌표(Spatial Coordinate), 스케일 인덱스(Scale Index), 방향 인덱스(Orientation Index)를 포함하는 다차원 표현(Multidimensional Representation)으로 구성될 수 있다. 이미지의 각각의 위치(Image Location)는 서로 다른 주파수 및 방향성 구성 요소(Frequency and Directional Component)의 강도를 설명하는 측정값의 집합(Collection of Measurements)과 연관된다. 이러한 표현은 단일 강도 이미지(Single Intensity Image) 또는 전통적인 경계 맵(Conventional Edge Map)보다 지역적 시각 구조(Local Visual Structure)에 대한 더욱 풍부한 설명을 제공한다.

지배적 방향 추정(Dominant Orientation Estimation)은 특정 위치 또는 선택된 영역(Selected Region) 내부에서 가장 강한 필터 응답(Strongest Filter Response)과 연관된 방향을 식별하는 과정을 포함한다. 추정된 방향(Estimated Orientation)은 지역적 질감(Local Texture)의 지배적인 방향성 구성 요소(Prevailing Directional Component)를 설명한다. 그러나 거의 균일한 영역(Nearly Uniform Region)과 등방성 질감(Isotropic Texture)은 명확하게 정의된 지배적 방향을 나타내지 않을 수 있으므로 신뢰할 수 있는 추정(Reliable Estimation)을 위해서는 충분한 응답 에너지(Response Energy)가 필요하다.

지배적 스케일 추정(Dominant Scale Estimation)은 가장 강한 정규화된 응답(Strongest Normalized Response)과 연관된 공간 주파수 또는 파장을 식별함으로써 유사한 원리를 따른다. 이러한 측정값은 반복적 구조의 특징적 간격(Characteristic Spacing)에 대한 정보를 제공한다. 커널 에너지(Kernel Energy)와 공간적 지지 영역(Spatial Support)의 차이는 스케일 사이의 응답을 비교할 때 체계적 편향(Systematic Bias)을 발생시킬 수 있으므로 적절한 필터 정규화(Filter Normalization)가 필수적이다.

방향 에너지 분포(Orientation Energy Distribution)는 단일 지배적 방향(Single Dominant Direction)보다 더욱 상세한 정보를 제공한다. 표본 추출된 모든 방향(Sampled Orientation)에 걸쳐 상대적 응답 강도(Relative Response Strength)를 조사함으로써 컴퓨터 비전 시스템(Computer Vision System)은 질감이 하나의 지배적 방향, 여러 경쟁적 방향(Competing Direction), 또는 비교적 균일한 방향성 분포(Uniform Directional Distribution)를 포함하는지를 식별할 수 있다. 이러한 측정값은 비등방성 질감(Anisotropic Texture)과 근사적으로 등방성인 질감(Approximately Isotropic Texture)을 구별하는 데 유용하다.

스케일 에너지 분포(Scale Energy Distribution)는 이와 유사하게 구조적 정보(Structural Information)가 여러 공간 주파수에 걸쳐 어떻게 분포하는지를 설명한다. 미세한 반복적 구성 요소(Fine Repetitive Component)가 지배적인 질감은 짧은 파장에서 더욱 강한 응답을 나타낼 수 있는 반면, 더욱 넓은 구조(Broader Structure)를 포함하는 질감은 긴 파장에서 더욱 큰 에너지를 생성할 수 있다. 복잡한 재료(Complex Material)는 여러 스케일에 걸쳐 상당한 응답을 생성하는 경우가 많으며, 이는 재료의 계층적 구조 구성(Hierarchical Structural Composition)을 반영한다.

지역적 에너지 집계(Local Energy Aggregation)는 공간적 이웃 영역(Spatial Neighborhood) 내부에서 응답 크기를 요약함으로써 가보르 스케일 및 방향 측정값(Gabor Scale and Orientation Measurement)의 안정성(Stability)을 향상시킨다. 응답 크기의 제곱(Squared Magnitude)을 평균화(Averaging)하거나 합산(Summation)하면 작은 위치 변화(Small Positional Variation)와 고립된 응답 변동(Isolated Response Fluctuation)에 대한 민감도가 감소한다. 과도한 공간적 평활화(Excessive Spatial Smoothing)를 발생시키지 않으면서 지역화된 구조적 변화(Localized Structural Change)를 보존할 수 있도록 집계 윈도우(Aggregation Window)를 신중하게 선택해야 한다.

다중 스케일 및 다중 방향 가보르 표현(Multi-scale and Multi-orientation Gabor Representation)은 통계적 집계(Statistical Aggregation)를 통해 고정 길이 특징 벡터(Fixed-length Feature Vector)로 변환될 수 있다. 평균 응답 크기(Mean Response Magnitude), 표준편차(Standard Deviation), 평균 에너지(Average Energy), 기타 분포 측정값(Distribution Measurement)은 각각의 필터 구성에 대해 독립적으로 계산될 수 있다. 이러한 기술자(Descriptor)는 질감 분류(Texture Classification), 재료 인식(Material Recognition), 유사도 기반 이미지 검색(Similarity-based Image Retrieval)에 적합한 압축된 표현(Compact Representation)을 제공한다.

회전 강건성(Rotation Robustness)은 여러 방향에 걸쳐 응답 측정값(Response Measurement)을 집계하거나 추정된 지배적 방향에 따라 방향 채널(Orientation Channel)을 정렬함으로써 도입될 수 있다. 그러나 방향 집계(Orientation Aggregation)는 방향성 질감(Directional Texture)을 구별하는 데 중요한 정보를 제거할 수 있다. 지배적 방향 정렬(Dominant Orientation Alignment)은 더욱 많은 방향성 구조를 보존할 수 있지만, 이러한 접근 방식의 신뢰성(Reliability)은 방향 추정 과정(Orientation Estimation Process)의 안정성에 의존한다.

스케일 강건성(Scale Robustness)은 인접한 공간 주파수(Neighboring Spatial Frequency)에 걸쳐 응답을 비교하거나 추정된 지배적 스케일에 따라 특징 표현(Feature Representation)을 정렬함으로써 향상될 수 있다. 그럼에도 불구하고 유한한 가보르 필터 뱅크(Finite Gabor Filter Bank)는 완전한 스케일 불변성(Complete Scale Invariance)을 자동으로 제공하지는 않는다. 이미지 해상도(Image Resolution), 객체 거리(Object Distance), 물리적 배율(Physical Magnification)의 변화는 구조적 정보를 선택된 필터가 포괄하는 주파수 범위(Frequency Range) 밖으로 이동시킬 수 있다.

영상 획득 조건(Image Acquisition Condition)은 가보르 스케일 측정값(Gabor Scale Measurement)을 해석하는 데 중요한 역할을 한다. 픽셀 단위로 표현된 파장은 영상 획득 기하학(Imaging Geometry)과 공간 보정(Spatial Calibration)이 알려진 경우에만 물리적 크기(Physical Dimension)에 대응한다. 산업용 검사(Industrial Inspection)에서 일관된 카메라 거리(Camera Distance), 광학 배율(Optical Magnification), 이미지 해상도를 유지하면 필터 응답이 비교 가능한 물리적 표면 구조(Physical Surface Structure)에 대응하도록 하는 데 도움이 된다.

주파수 및 방향 대역폭(Frequency and Orientation Bandwidth)은 인접한 가보르 필터 사이의 중첩(Overlap)에 영향을 미친다. 지나치게 좁은 대역폭(Excessively Narrow Bandwidth)은 표본 추출된 주파수 또는 방향 사이에 공백(Gap)을 남길 수 있는 반면, 지나치게 넓은 대역폭(Excessively Broad Bandwidth)은 중복된 응답(Redundant Response)을 생성할 수 있다. 잘 설계된 필터 뱅크(Well-designed Filter Bank)는 대상 이미지(Target Image)의 구조적 특성에 따라 적용 범위(Coverage), 선택성(Selectivity), 공간적 지역화, 계산 효율성(Computational Efficiency) 사이의 균형을 유지한다.

실제 구현(Practical Implementation)에서는 디지털 이미지의 표본 추출 한계(Sampling Limitation)도 고려해야 한다. 나이퀴스트 한계(Nyquist Limit)에 접근하는 공간 주파수는 에일리어싱(Aliasing)과 불충분한 표본 추출(Insufficient Sampling)의 영향을 받을 수 있는 반면, 매우 긴 파장은 더욱 큰 커널(Larger Kernel)과 충분한 이미지 크기(Adequate Image Dimension)를 요구한다. 의미 있고 수치적으로 신뢰할 수 있는 필터 응답(Numerically Reliable Filter Response)을 획득하기 위해서는 현실적인 주파수 범위와 충분한 커널 지지 영역(Sufficient Kernel Support)을 선택하는 것이 필수적이다.

필터 뱅크에 추가적인 스케일과 방향이 통합됨에 따라 계산 요구량은 증가한다. 큰 스케일의 필터(Large-scale Filter)는 일반적으로 더욱 큰 합성곱 커널(Convolutional Kernel)을 요구하므로 처리 비용(Processing Cost)을 더욱 증가시킨다. 효율적인 구현(Efficient Implementation)은 중요한 구조적 정보를 보존하면서 계산 오버헤드(Computational Overhead)를 감소시키기 위해 주파수 영역 합성곱(Frequency-domain Convolution), 병렬 처리(Parallel Processing), GPU 가속(GPU Acceleration), 신중하게 선택된 필터 부분집합(Selected Subset of Filters)을 사용할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 가보르 스케일 및 방향 분석은 직조 직물(Woven Fabric), 기계 가공 표면(Machined Surface), 복합 재료(Composite Material), 질감이 있는 제조 부품(Textured Manufacturing Component)의 검사를 지원할 수 있다. 비정상적인 긁힘(Abnormal Scratch), 손상된 섬유 구조(Disrupted Fiber), 불규칙한 홈(Irregular Groove)은 지배적 방향 또는 공간 주파수 에너지(Spatial Frequency Energy)의 변화를 발생시킬 수 있다. 이러한 측정값을 대표성 있는 기준 질감(Representative Reference Texture)과 비교하면 잠재적인 표면 결함(Potential Surface Defect)을 체계적으로 특성화할 수 있다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 계층적 합성곱 처리(Hierarchical Convolutional Processing)를 통해 다중 스케일 및 방향 민감형 특징(Multi-scale and Orientation-sensitive Feature)을 학습할 수 있다. 명시적 가보르 표현(Explicit Gabor Representation)은 사전에 정의된 공간 주파수 및 방향성 측정값(Predefined Spatial Frequency and Directional Measurement)을 도입함으로써 이러한 학습된 특징(Learned Feature)을 보완할 수 있다. 하이브리드 아키텍처(Hybrid Architecture)는 선택된 가보르 응답 맵을 추가적인 입력 채널(Additional Input Channel)로 통합하거나 통계적 가보르 기술자(Statistical Gabor Descriptor)를 학습된 특징 임베딩(Learned Feature Embedding)과 결합할 수 있다.

궁극적으로 가보르 스케일 및 방향 분석(Gabor Scale and Orientation Analysis)은 시각적 구조(Visual Structure)가 여러 공간적 크기와 방향에 걸쳐 어떻게 구성되는지를 이해하기 위한 체계적인 프레임워크(Systematic Framework)를 제공한다. 지역화된 주파수 분석(Localized Frequency Analysis), 방향성 필터링(Directional Filtering), 에너지 측정(Energy Measurement), 통계적 집계(Statistical Aggregation), 다중 스케일 표현(Multi-scale Representation)의 결합은 고전적 질감 인식(Classical Texture Recognition)과 현대 합성곱 시각 특징 학습(Modern Convolutional Visual Feature Learning)을 위한 중요한 기반(Foundation)을 확립한다.

## 02.20 Wavelet Transform and Multi Resolution [w/Code]

![](images/image22.png){width="7.268055555555556in" height="7.268055555555556in"}

웨이블릿 변환(Wavelet Transform)은 고전적 컴퓨터 비전(Classical Computer Vision)과 신호 처리(Signal Processing)에서 여러 공간 해상도(Spatial Resolution)에 걸쳐 이미지 구조(Image Structure)를 분석하는 데 사용되는 수학적 기법(Mathematical Technique)이다. 전체 신호의 주파수 구성(Frequency Composition)을 주로 설명하는 전통적인 주파수 분석(Conventional Frequency Analysis)과 달리, 웨이블릿 분석(Wavelet Analysis)은 공간적 위치(Spatial Position)와 주파수 특성(Frequency Characteristic) 모두에 대한 지역화된 정보(Localized Information)를 제공한다. 이러한 특성은 복잡한 시각적 패턴(Complex Visual Pattern)을 분석하는 데 특히 유용하다.

디지털 이미지(Digital Image)는 서로 다른 공간 스케일(Spatial Scale)에 걸쳐 분포된 구조적 정보(Structural Information)를 포함하는 경우가 많다. 미세 스케일 구조(Fine-scale Structure)에는 경계(Edge), 긁힘(Scratch), 작은 결함(Small Defect), 상세한 표면 질감(Detailed Surface Texture)이 포함되는 반면, 거친 스케일 구조(Coarse-scale Structure)는 더욱 넓은 객체 형태(Object Shape), 조명 변화(Illumination Variation), 지역적 강도 패턴(Regional Intensity Pattern)을 나타낸다. 웨이블릿 변환은 이러한 구성 요소의 공간적 관계(Spatial Relationship)를 보존하면서 분리하기 위한 체계적인 프레임워크(Systematic Framework)를 제공한다.

웨이블릿 분석의 기본 개념(Fundamental Concept)은 모 웨이블릿(Mother Wavelet)이라고 하는 지역화된 수학적 함수(Localized Mathematical Function)의 스케일 조정 및 평행 이동된 형태를 통해 신호를 표현하는 것이다. 스케일 조정(Scaling)은 웨이블릿의 공간적 범위(Spatial Extent)와 특징적 주파수(Characteristic Frequency)를 변화시키는 반면, 평행 이동(Translation)은 신호 내부에서 웨이블릿의 위치를 변화시킨다. 이러한 연산(Operation)을 결합하면 서로 다른 해상도(Resolution)와 위치(Location)에서 이미지 구조를 조사할 수 있다.

푸리에 분석(Fourier Analysis)에 사용되는 사인파 함수(Sinusoidal Function)와 달리, 웨이블릿 함수(Wavelet Function)는 지역화되어 있으며 일반적으로 제한적이거나 빠르게 감쇠하는 공간 영역(Spatial Region) 내부에서 진동 특성(Oscillatory Behavior)을 나타낸다. 이러한 지역화(Localization)는 웨이블릿 변환이 이미지 내부에서 특정 주파수 구성 요소(Frequency Component)가 발생하는 위치를 식별할 수 있도록 한다. 결과적으로 웨이블릿 분석은 통계적 특성(Statistical Characteristic)과 주파수 특성이 공간적 위치에 따라 변화하는 비정상 신호(Nonstationary Signal)를 분석하는 데 특히 효과적이다.

스케일 매개변수(Scale Parameter)는 모 웨이블릿에 적용되는 압축(Compression) 또는 확장(Expansion)의 정도를 결정한다. 작은 스케일(Small Scale)은 빠르게 변화하는 신호 구성 요소(Rapidly Changing Signal Component)와 미세한 구조적 세부 정보(Fine Structural Detail)에 응답하는 압축된 웨이블릿(Compressed Wavelet)에 대응한다. 큰 스케일(Large Scale)은 느린 변화(Slow Variation)와 더욱 넓은 공간적 구조(Broader Spatial Structure)를 포착하는 확장된 웨이블릿(Expanded Wavelet)에 대응한다. 이러한 관계는 다중 해상도 이미지 분석(Multi-resolution Image Analysis)의 기반을 확립한다.

평행 이동 매개변수(Translation Parameter)는 웨이블릿 함수가 적용되는 공간적 위치를 결정한다. 이미지 전체에 걸쳐 웨이블릿을 이동시킴으로써 변환은 지역적 이미지 구조(Local Image Structure)와 선택된 웨이블릿 함수 사이의 유사도(Similarity)를 측정한다. 결과적인 웨이블릿 계수(Wavelet Coefficient)는 특정 위치와 스케일에서 지역화된 구조적 구성 요소(Localized Structural Component)의 강도(Strength)와 극성(Polarity)을 설명한다.

연속 웨이블릿 변환(Continuous Wavelet Transform, CWT)은 수학적 정식화(Mathematical Formulation)에서 연속적으로 변화하는 스케일 및 평행 이동 매개변수(Scale and Translation Parameter)에 걸쳐 웨이블릿 계수를 계산한다. 수치적 구현(Numerical Implementation)은 이산 표본(Discrete Sample)을 사용하여 이러한 과정을 근사화(Approximation)한다. 연속 웨이블릿 변환은 지역화된 주파수 변화(Localized Frequency Variation)에 대한 상세한 정보를 제공하지만, 높은 중복성을 가진 표현(Highly Redundant Representation)은 계산 및 메모리 요구량(Computational and Memory Requirement)을 증가시킬 수 있다.

이산 웨이블릿 변환(Discrete Wavelet Transform, DWT)은 체계적으로 선택된 스케일과 위치에서 웨이블릿 함수를 평가함으로써 이러한 중복성(Redundancy)을 감소시킨다. 전통적인 구현 방식(Conventional Implementation)은 공간 해상도가 2의 배수 단위로 변화하는 이진 스케일링(Dyadic Scaling)을 빈번하게 사용한다. 이러한 구조화된 표본 추출 전략(Structured Sampling Strategy)은 효율적인 계산(Efficient Computation)을 가능하게 하며, 실제 이미지 처리 응용 분야(Practical Image Processing Application)에 적합한 압축된 표현(Compact Representation)을 생성한다.

다중 해상도 분석(Multi-resolution Analysis, MRA)은 많은 이산 웨이블릿 변환의 기반이 되는 수학적 프레임워크(Mathematical Framework)를 제공한다. 이는 점진적으로 서로 다른 해상도와 연관된 일련의 중첩 근사 공간(Nested Approximation Space)을 통해 신호를 표현한다. 인접한 근사 수준(Adjacent Approximation Level)을 구분하는 정보는 해당 세부 구성 요소(Detail Component)에 의해 포착되며, 이를 통해 원본 신호(Original Signal)를 거친 근사 표현(Coarse Approximation)과 미세한 구조적 변화(Fine Structural Variation)의 결합으로 설명할 수 있다.

이산 웨이블릿 변환의 실제 구현(Practical Implementation)은 일반적으로 상호 보완적인 저역 통과 필터(Low-pass Filter)와 고역 통과 필터(High-pass Filter)에 의존한다. 저역 통과 필터는 느리게 변화하는 신호 구성 요소(Slowly Varying Signal Component)를 추출하는 반면, 고역 통과 필터는 지역화된 강도 전이(Localized Intensity Transition)와 빠르게 변화하는 구조(Rapidly Varying Structure)를 강조한다. 이러한 필터는 입력 신호(Input Signal)를 근사 계수(Approximation Coefficient)와 세부 계수(Detail Coefficient)로 분리하는 분석 필터 뱅크(Analysis Filter Bank)를 형성한다.

필터링 연산(Filtering Operation) 이후 다운샘플링(Downsampling)은 일정한 간격으로 배치된 표본을 유지함으로써 계수의 개수(Number of Coefficients)를 감소시킨다. 전통적인 이진 웨이블릿 분해(Dyadic Wavelet Decomposition)에서는 필터링된 각각의 1차원 신호(One-dimensional Signal)가 2배의 비율로 다운샘플링된다. 이러한 과정은 적절한 완전 복원 필터 뱅크(Perfect-reconstruction Filter Bank)가 사용되는 경우 복원(Reconstruction)에 필요한 정보를 보존하면서 표현 크기(Representation Size)를 감소시킨다.

2차원 웨이블릿 변환(Two-dimensional Wavelet Transform)은 두 공간 축(Spatial Axis)을 따라 1차원 필터링 연산(One-dimensional Filtering Operation)을 적용함으로써 이러한 원리를 디지털 이미지로 확장한다. 이미지는 수평 차원(Horizontal Dimension)과 수직 차원(Vertical Dimension)에서 저역 통과 필터와 고역 통과 필터의 조합을 사용하여 처리된다. 두 축을 따라 다운샘플링을 수행한 이후, 분해 과정(Decomposition Process)은 서로 다른 공간 주파수 정보(Spatial Frequency Information)의 조합을 나타내는 4개의 부대역(Subband)을 생성한다.

LL 부대역(LL Subband)은 두 공간 차원 모두에서 저주파 정보(Low-frequency Information)를 포함하며 원본 이미지(Original Image)의 거친 근사 표현(Coarse Approximation)을 나타낸다. LH 및 HL 부대역(LH and HL Subband)은 저주파 정보와 고주파 정보(High-frequency Information)가 혼합된 형태를 포함하며, 서로 다른 공간 축과 연관된 구조적 변화(Structural Variation)를 강조한다. HH 부대역(HH Subband)은 두 차원 모두에서 고주파 정보를 포함하며 대각선 세부 정보(Diagonal Detail)와 기타 미세 스케일 변화(Fine-scale Variation)를 포착한다.

수평 및 수직 세부 부대역(Horizontal and Vertical Detail Subband)의 정확한 해석은 특정 구현 방식에서 사용되는 필터링 순서(Filtering Order)와 명명 규약(Naming Convention)에 의존한다. 하나의 공간 축을 따른 고역 통과 응답(High-pass Response)은 해당 축을 따른 강도 변화(Intensity Change)를 강조하며, 이는 수직 방향으로 연장되는 시각적 경계(Visible Edge)에 대응할 수 있다. 따라서 방향성 웨이블릿 계수(Directional Wavelet Coefficient)를 해석할 때 일관된 규약(Consistent Convention)이 필수적이다.

다단계 웨이블릿 분해(Multi-level Wavelet Decomposition)는 이전 분해 수준(Previous Decomposition Level)에서 획득된 근사 부대역(Approximation Subband)에 변환을 재귀적으로 적용함으로써 수행된다. 각각의 연속적인 수준(Successive Level)은 추가적인 세부 부대역(Detail Subband)과 함께 더욱 낮은 해상도의 근사 표현(Lower-resolution Approximation)을 생성한다. 이러한 계층적 과정(Hierarchical Process)은 이전 분해 수준에서 획득된 미세 스케일 세부 정보를 유지하면서 이미지 정보를 점진적으로 더욱 거친 공간 스케일(Coarser Spatial Scale)로 분리한다.

예를 들어 3단계 2차원 웨이블릿 분해(Three-level Two-dimensional Wavelet Decomposition)는 세 개의 방향성 세부 부대역 집합(Directional Detail Subband Set)과 하나의 최종 근사 부대역(Final Approximation Subband)을 생성한다. 첫 번째 분해 수준은 비교적 미세한 구조적 변화를 포착하는 반면, 후속 수준(Subsequent Level)은 점진적으로 더욱 넓은 공간적 패턴(Spatial Pattern)을 표현한다. 이상적인 이진 표본 추출 조건(Ideal Dyadic Sampling Condition)에서 완전한 임계 표본 추출 표현(Critically Sampled Representation)은 원본 이미지와 동일한 전체 계수 개수(Total Number of Coefficients)를 포함한다.

하르 웨이블릿(Haar Wavelet)은 가장 단순한 웨이블릿 함수 중 하나이며 다중 해상도 분석에 대한 직관적인 소개(Intuitive Introduction)를 제공한다. 하르 웨이블릿의 근사 계수는 인접 표본(Neighboring Sample)의 정규화된 합(Normalized Sum)으로부터 획득되는 반면, 세부 계수는 정규화된 차이(Normalized Difference)로부터 획득된다. 이러한 기본 연산(Elementary Operation)은 지역적 평균화(Local Averaging)와 강도 차이(Intensity Difference)가 여러 해상도에 걸쳐 신호 정보를 어떻게 공동으로 표현할 수 있는지를 보여준다.

더욱 발전된 웨이블릿 계열(Wavelet Family)에는 도베시 웨이블릿(Daubechies Wavelet), 심릿(Symlets), 코이플릿(Coiflets), 쌍직교 웨이블릿(Biorthogonal Wavelet)이 포함된다. 이러한 계열은 공간적 지지 영역(Spatial Support), 평활성(Smoothness), 대칭성(Symmetry), 직교성(Orthogonality), 소멸 모멘트의 개수(Number of Vanishing Moments)와 같은 특성에서 차이를 나타낸다. 적절한 웨이블릿 계열을 선택하면 특정 이미지의 구조적 특성(Structural Characteristic)과 응용 분야 요구 사항(Application Requirement)에 맞추어 변환을 조정할 수 있다.

소멸 모멘트(Vanishing Moment)는 이상적인 조건(Ideal Condition)에서 웨이블릿 함수가 지정된 차수(Degree)보다 낮은 다항식 신호(Polynomial Signal)에 대해 0의 응답(Zero Response)을 생성할 수 있는 능력을 설명한다. 더욱 많은 소멸 모멘트를 가진 웨이블릿은 지역화된 불규칙성(Localized Irregularity)을 강조하면서 특정한 완만한 배경 구성 요소(Smoothly Varying Background Component)를 억제할 수 있다. 그러나 소멸 모멘트의 개수를 증가시키면 더 긴 필터(Longer Filter)가 필요한 경우가 많으며, 이는 공간적 지역화(Spatial Localization)와 계산 효율성(Computational Efficiency)에 영향을 미칠 수 있다.

직교 웨이블릿 변환(Orthogonal Wavelet Transform)은 기저 함수(Basis Function)가 서로 직교하는 표현을 제공한다. 적절한 정규화(Normalization)와 경계 조건(Boundary Condition)에서 이러한 변환은 신호 에너지(Signal Energy)를 보존하며 효율적인 복원을 지원한다. 반면 쌍직교 웨이블릿 변환(Biorthogonal Wavelet Transform)은 상호 보완적인 분석 함수(Analysis Function)와 합성 함수(Synthesis Function)를 사용하여 대칭 필터(Symmetric Filter)를 설계하고 복원 특성(Reconstruction Characteristic)을 제어하는 데 더욱 높은 유연성(Flexibility)을 제공한다.

역 웨이블릿 변환(Inverse Wavelet Transform, IWT)은 근사 계수와 세부 계수로부터 원본 이미지를 복원한다. 복원 과정은 일반적으로 부대역 계수(Subband Coefficient)의 업샘플링(Upsampling), 합성 필터(Synthesis Filter)의 적용, 결과적인 신호의 결합(Combination)을 포함한다. 분석 및 합성 필터 뱅크(Analysis and Synthesis Filter Bank)가 완전 복원 조건(Perfect-reconstruction Condition)을 충족하는 경우 수치적 반올림 오차(Numerical Rounding Error)를 제외하고 원본 이미지를 복원할 수 있다.

웨이블릿 기반 이미지 압축(Wavelet-based Image Compression)은 많은 자연 이미지(Natural Image)가 비교적 적은 개수의 유의미한 웨이블릿 계수(Significant Wavelet Coefficient)를 사용하여 효과적으로 표현될 수 있다는 관찰을 활용한다. 평활한 이미지 영역(Smooth Image Region)은 작은 세부 계수를 생성하는 경우가 많은 반면, 경계와 중요한 구조(Important Structure)는 더욱 큰 응답을 생성한다. 따라서 양자화(Quantization)와 선택적 계수 부호화(Selective Coefficient Encoding)는 복원 품질(Reconstruction Quality)을 제어하면서 저장 공간 요구량(Storage Requirement)을 감소시킬 수 있다.

웨이블릿 기반 이미지 잡음 제거(Wavelet-based Image Denoising)는 의미 있는 이미지 구조(Meaningful Image Structure)보다는 불필요한 잡음(Unwanted Noise)을 나타낼 가능성이 높은 계수를 수정함으로써 작동한다. 경성 임계값 처리(Hard Thresholding)는 크기가 지정된 임계값(Threshold)보다 작은 계수를 제거하는 반면, 연성 임계값 처리(Soft Thresholding)는 유지된 계수의 크기까지 추가적으로 감소시킨다. 임계값 선택(Threshold Selection)은 잡음 억제(Noise Suppression)와 미세한 구조적 정보(Fine Structural Information)의 보존 사이에서 균형을 유지해야 한다.

웨이블릿 계수는 통계적 질감 기술자(Statistical Texture Descriptor)로 변환될 수도 있다. 계수의 평균 절댓값(Mean Absolute Coefficient Value), 분산(Variance), 표준편차(Standard Deviation), 엔트로피(Entropy), 평균 에너지(Average Energy)는 각각의 부대역과 분해 수준에 대해 독립적으로 계산될 수 있다. 이러한 측정값을 결합하면 여러 공간 스케일과 방향성 구성 요소(Directional Component)에 걸친 질감 정보(Texture Information)의 분포를 특성화하는 다중 해상도 특징 벡터(Multi-resolution Feature Vector)가 생성된다.

지역적 웨이블릿 에너지 맵(Local Wavelet Energy Map)은 선택된 이웃 영역(Selected Neighborhood) 내부에서 계수의 크기(Coefficient Magnitude) 또는 계수의 제곱(Squared Coefficient)을 집계(Aggregation)함으로써 공간적 정보(Spatial Information)를 보존한다. 이러한 맵은 비정상적인 주파수 특성(Unusual Frequency Characteristic), 구조적 불규칙성(Structural Irregularity), 급격한 질감 전이(Abrupt Texture Transition)를 포함하는 영역을 드러낼 수 있다. 이러한 표현은 질감 분할(Texture Segmentation), 지역화된 이상 검출(Localized Anomaly Detection), 산업용 표면 검사(Industrial Surface Inspection)에 특히 유용하다.

전통적인 임계 표본 추출 이산 웨이블릿 변환(Critically Sampled Discrete Wavelet Transform)은 다운샘플링이 입력 구조(Input Structure)와 표본 추출 격자(Sampling Grid) 사이의 정렬(Alignment)을 변화시키기 때문에 공간적 평행 이동(Spatial Translation)에 민감하다. 작은 이미지 변위(Small Image Displacement)조차 개별 웨이블릿 계수를 상당히 변화시킬 수 있다. 객체 위치(Object Position) 또는 이미지 정렬(Image Alignment)의 변화를 포함하는 인식 작업(Recognition Task)을 위한 특징 기술자(Feature Descriptor)를 구성할 때 이러한 한계(Limitation)를 고려해야 한다.

정상 웨이블릿 변환(Stationary Wavelet Transform, SWT)은 다운샘플링 연산을 제거하고 연속적인 분해 수준에서 필터를 확장함으로써 평행 이동 민감도(Translation Sensitivity) 문제를 해결한다. 결과적으로 부대역 맵(Subband Map)은 입력 이미지(Input Image)의 공간적 크기(Spatial Dimension)를 유지한다. 이러한 접근 방식은 평행 이동 안정성(Translation Stability)을 향상시키지만 추가적인 메모리 및 계산 자원(Memory and Computational Resource)을 요구하는 중복 표현(Redundant Representation)을 생성한다.

웨이블릿 패킷 분해(Wavelet Packet Decomposition)는 근사 부대역과 세부 부대역 모두에 대해 추가적인 분해(Further Decomposition)를 수행할 수 있도록 함으로써 전통적인 다중 해상도 분석을 확장한다. 이러한 과정은 공간 주파수 정보에 대한 더욱 유연한 분할(Flexible Partitioning)을 생성한다. 웨이블릿 패킷(Wavelet Packet)은 전통적인 근사 기반 분해(Approximation-based Decomposition)가 상대적으로 덜 명시적으로 표현하는 중간 주파수 대역(Intermediate-frequency Band) 또는 고주파 대역(High-frequency Band)에 중요한 판별적 구조(Discriminative Structure)가 존재할 때 특히 유용하다.

가보르 필터 뱅크(Gabor Filter Bank)와 비교할 때 웨이블릿 변환은 계층적 분해(Hierarchical Decomposition)와 신호 복원(Signal Reconstruction)을 위한 더욱 구조화된 프레임워크를 제공한다. 가보르 필터(Gabor Filter)는 선호 공간 주파수(Preferred Spatial Frequency)와 방향(Orientation)에 대한 유연한 제어(Flexible Control)를 제공하는 반면, 전통적인 이산 웨이블릿(Conventional Discrete Wavelet)은 효율적인 다중 해상도 표현(Efficient Multi-resolution Representation)을 강조한다. 두 접근 방식은 고전적 질감 분석(Classical Texture Analysis)과 수작업 특징 추출(Handcrafted Feature Extraction)을 위한 상호 보완적인 기능(Complementary Capability)을 제공한다.

실제 웨이블릿 구현(Practical Wavelet Implementation)에서는 경계 확장(Boundary Extension), 분해 깊이(Decomposition Depth), 필터 길이(Filter Length), 입력 이미지 크기(Input Image Dimension)를 신중하게 고려해야 한다. 대칭 반사(Symmetric Reflection), 주기적 확장(Periodic Extension), 제로 패딩(Zero Padding)과 같은 경계 확장 방법(Boundary Extension Method)은 이미지 경계(Image Border) 근처의 계수에 영향을 미친다. 과도한 분해 깊이(Excessive Decomposition Depth)는 남아 있는 근사 표현이 필터 지지 영역(Filter Support)에 비해 지나치게 작아지는 경우 신뢰성이 낮은 표현(Unreliable Representation)을 생성할 수도 있다.

PyWavelets와 같은 파이썬 라이브러리(Python Library)는 연속 웨이블릿 변환, 이산 웨이블릿 변환, 정상 웨이블릿 변환, 다단계 웨이블릿 변환(Multi-level Wavelet Transform)을 구현하기 위한 실용적인 함수(Practical Function)를 제공한다. dwt2, wavedec2, idwt2, waverec2와 같은 함수는 2차원 분해(Two-dimensional Decomposition)와 복원을 지원한다. 신뢰할 수 있는 구현(Reliable Implementation)을 위해서는 전체 처리 파이프라인(Processing Pipeline)에 걸쳐 일관된 웨이블릿 선택(Wavelet Selection), 경계 처리(Boundary Handling), 계수 순서(Coefficient Ordering), 수치 정밀도(Numerical Precision)가 필요하다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 웨이블릿 변환은 서로 다른 공간 스케일에서 발생하는 긁힘(Scratch), 균열(Crack), 부식(Corrosion), 재료 불규칙성(Material Irregularity), 제조 결함(Manufacturing Defect)의 검출을 지원할 수 있다. 미세 스케일 세부 계수(Fine-scale Detail Coefficient)는 작은 표면 불연속성(Small Surface Discontinuity)을 드러낼 수 있는 반면, 거친 스케일 구성 요소(Coarse-scale Component)는 더욱 넓은 구조적 이상(Broader Structural Abnormality)을 설명한다. 여러 해상도에 걸쳐 측정값을 결합하면 검사 대상 표면(Inspected Surface)을 더욱 포괄적으로 특성화할 수 있다.

웨이블릿 분석은 시각적 정보(Visual Information)가 상당히 서로 다른 특징적 크기(Characteristic Dimension)를 가진 구조를 포함하는 의료 영상(Medical Imaging), 원격 탐사(Remote Sensing), 로봇 인지(Robotic Perception)에서도 유용하다. 다중 해상도 분해(Multi-resolution Decomposition)는 미세한 해부학적 세부 정보(Fine Anatomical Detail), 환경적 질감(Environmental Texture), 더욱 넓은 공간적 패턴(Broader Spatial Pattern)을 분리할 수 있다. 그러나 신뢰할 수 있는 해석(Reliable Interpretation)을 위해서는 적절한 공간 보정(Spatial Calibration)과 대표성 있는 응용 분야별 데이터셋(Representative Application-specific Dataset)을 기반으로 한 검증(Validation)이 필요하다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 웨이블릿 기반 다중 해상도 분석(Wavelet-based Multi-resolution Analysis)과 여러 개념적 유사성(Conceptual Similarity)을 공유한다. 합성곱 계층(Convolutional Layer)은 지역화된 구조적 정보를 추출하는 반면, 스트라이드 연산(Strided Operation)과 풀링(Pooling)은 공간 해상도를 점진적으로 감소시킨다. 그러나 고정 웨이블릿 필터 뱅크(Fixed Wavelet Filter Bank)와 달리 전통적인 CNN 필터는 학습 데이터(Training Data)로부터 학습되며, 일반적으로 완전 복원 조건을 통해 정보를 보존하도록 제약되지 않는다.

하이브리드 웨이블릿-CNN 아키텍처(Hybrid Wavelet-CNN Architecture)는 웨이블릿 부대역(Wavelet Subband)을 추가적인 입력 채널(Additional Input Channel)로 통합하거나 전통적인 다운샘플링 연산(Conventional Downsampling Operation)을 웨이블릿 분해 계층(Wavelet Decomposition Layer)으로 대체할 수 있다. 이러한 접근 방식은 일반적인 풀링(Ordinary Pooling)이 제거할 수 있는 일부 고주파 정보를 보존할 수 있다. 역 웨이블릿 변환은 이미지 복원(Image Restoration), 초해상도(Super-resolution), 분할(Segmentation), 기타 밀집 예측 작업(Dense Prediction Task)을 위한 복원 지향 아키텍처(Reconstruction-oriented Architecture)를 지원할 수도 있다.

궁극적으로 웨이블릿 변환(Wavelet Transform)과 다중 해상도 분석(Multi-resolution Analysis)은 공간적 위치(Spatial Position), 주파수 대역(Frequency Band), 계층적 해상도(Hierarchical Resolution)에 걸쳐 시각적 정보를 표현하기 위한 체계적인 프레임워크(Systematic Framework)를 제공한다. 지역화된 필터링(Localized Filtering), 근사화(Approximation), 세부 정보 추출(Detail Extraction), 통계적 집계(Statistical Aggregation), 신호 복원(Signal Reconstruction)의 결합은 고전적 컴퓨터 비전(Classical Computer Vision)과 현대 다중 스케일 시각 표현 학습(Modern Multi-scale Visual Representation Learning)을 위한 중요한 기반(Foundation)을 확립한다.

## 02.21 FFT DCT and Frequency Domain Vision [w/Code]

![](images/image23.png){width="7.268055555555556in" height="7.268055555555556in"}

주파수 영역 비전(Frequency-domain Vision)은 디지털 이미지(Digital Image)를 픽셀 강도(Pixel Intensity)를 통해 직접 표현하는 대신 공간 주파수 구성 요소(Spatial Frequency Component)를 통해 표현하는 고전적 컴퓨터 비전 접근 방식(Classical Computer Vision Approach)이다. 고속 푸리에 변환(Fast Fourier Transform, FFT)과 이산 코사인 변환(Discrete Cosine Transform, DCT)은 이러한 표현을 구성하기 위한 기본적인 계산 도구(Fundamental Computational Tool)이다. 이러한 변환은 반복적 패턴(Repetitive Pattern), 질감 구조(Texture Structure), 조명 변화(Illumination Variation), 이미지 세부 정보(Image Detail)에 대한 체계적인 분석(Systematic Analysis)을 가능하게 한다.

공간 주파수(Spatial Frequency)는 공간 좌표(Spatial Coordinate)에 따라 이미지 강도(Image Intensity)가 변화하는 비율을 설명한다. 저주파 구성 요소(Low-frequency Component)는 점진적인 강도 변화(Gradual Intensity Variation), 평활한 표면(Smooth Surface), 넓은 구조적 패턴(Broad Structural Pattern)을 나타내는 반면, 고주파 구성 요소(High-frequency Component)는 급격한 전이(Rapid Transition), 미세한 질감(Fine Texture), 경계(Edge), 특정 유형의 잡음(Noise)을 나타낸다. 대부분의 자연 이미지(Natural Image)는 여러 공간 스케일(Spatial Scale)에 걸쳐 분포된 주파수 구성 요소의 조합을 포함한다.

공간 영역(Spatial Domain)에서 주파수 영역(Frequency Domain)으로의 전환은 이미지 구조(Image Structure)에 대한 대안적인 관점(Alternative Perspective)을 제공한다. 공간 영역 분석(Spatial-domain Analysis)은 개별 픽셀(Individual Pixel)의 배열과 관계를 조사하는 반면, 주파수 영역 분석(Frequency-domain Analysis)은 이러한 배열을 구성하는 진동 성분(Oscillatory Component)을 조사한다. 이러한 표현 방식(Representation)은 수학적으로 서로 관련되어 있으며 시각적 인식(Visual Recognition)을 위한 상호 보완적 정보(Complementary Information)를 제공할 수 있다.

푸리에 분석(Fourier Analysis)의 수학적 기반(Mathematical Foundation)은 서로 다른 주파수(Frequency), 진폭(Amplitude), 위상(Phase)을 가진 사인파 함수(Sinusoidal Function)의 조합으로 신호를 표현하는 데 기반한다. 2차원 이미지 처리(Two-dimensional Image Processing)에서 이러한 함수는 수평 및 수직 공간 좌표(Horizontal and Vertical Spatial Coordinate)에 걸쳐 확장된다. 이러한 함수의 조합은 평활한 강도 분포(Smooth Intensity Distribution), 방향성 질감(Directional Texture), 급격한 강도 전이(Abrupt Intensity Transition)를 포함하는 복잡한 이미지 구조(Complex Image Structure)를 복원할 수 있다.

이산 푸리에 변환(Discrete Fourier Transform, DFT)은 유한한 표본 신호값(Finite Sampled Signal Value)의 시퀀스를 이에 대응하는 복소수값 주파수 계수(Complex-valued Frequency Coefficient)의 시퀀스로 변환한다. 디지털 이미지에서 2차원 이산 푸리에 변환(Two-dimensional DFT)은 두 개의 독립적인 축(Independent Axis)을 따라 공간 주파수 구성 요소를 표현한다. 각각의 계수(Coefficient)는 수평 및 수직 공간 주파수(Horizontal and Vertical Spatial Frequency)의 특정 조합이 원본 이미지(Original Image)에 기여하는 정도를 설명한다.

고속 푸리에 변환(Fast Fourier Transform, FFT)은 근본적으로 다른 수학적 변환(Mathematical Transformation)이 아니라 이산 푸리에 변환을 효율적으로 계산하기 위한 알고리즘(Efficient Algorithm)이다. N개의 표본(Sample)을 포함하는 1차원 이산 푸리에 변환(One-dimensional DFT)의 직접 계산(Direct Computation)은 약 O(N²)의 연산을 요구하는 반면, 일반적인 FFT 알고리즘(FFT Algorithm)은 이러한 계산 복잡도(Computational Complexity)를 O(N log N)으로 감소시킨다. 이러한 개선은 대규모 디지털 이미지(Large Digital Image)에 대한 주파수 영역 처리를 실용적으로 만든다.

2차원 고속 푸리에 변환(Two-dimensional FFT)은 이미지의 행(Row)과 열(Column)을 따라 1차원 푸리에 변환(One-dimensional Fourier Transform)을 순차적으로 적용함으로써 구현될 수 있다. M개의 행과 N개의 열을 포함하는 이미지의 경우 이러한 분리 가능 계산(Separable Computation)은 일반적으로 O(MN(log M + log N))의 연산을 요구한다. 현대 수치 계산 라이브러리(Modern Numerical Library)는 병렬 처리(Parallel Processing), 효율적인 메모리 접근(Efficient Memory Access), 하드웨어 가속(Hardware Acceleration)을 활용하는 최적화된 구현(Optimized Implementation)을 제공한다.

이미지의 푸리에 표현(Fourier Representation)은 실수부(Real Component)와 허수부(Imaginary Component)로 구성된 복소수값 계수(Complex-valued Coefficient)를 포함한다. 이러한 구성 요소는 크기 표현(Magnitude Representation)과 위상 표현(Phase Representation)으로 변환될 수 있다. 크기(Magnitude)는 각각의 공간 주파수 구성 요소의 강도(Strength)를 설명하는 반면, 위상(Phase)은 상대적 공간 정렬(Relative Spatial Alignment)을 설명하며 이미지 구조의 구성(Organization of Image Structure)에 대한 필수적인 정보를 제공한다.

푸리에 크기 스펙트럼(Fourier Magnitude Spectrum)은 일반적으로 이미지 내부의 공간 주파수 분포(Spatial Frequency Distribution)를 조사하는 데 사용된다. 저주파 계수(Low-frequency Coefficient)는 고주파 계수(High-frequency Coefficient)보다 상당히 큰 크기를 가지는 경우가 많으므로 해석 가능성(Interpretability)을 향상시키기 위해 로그 스케일링(Logarithmic Scaling)이 빈번하게 적용된다. 이러한 변환은 복원(Reconstruction)에 사용되는 기본 푸리에 계수(Fourier Coefficient)를 변경하지 않으면서 상대적으로 약한 주파수 구성 요소를 더욱 명확하게 구별할 수 있도록 한다.

위상 스펙트럼(Phase Spectrum)은 시각적 구조(Visual Structure)의 공간적 배열(Spatial Arrangement)을 보존하는 데 필수적인 역할을 한다. 유사한 크기 스펙트럼(Magnitude Spectrum)을 가진 이미지라도 위상 정보(Phase Information)가 서로 다르면 상당히 다른 시각적 형태(Visual Appearance)를 나타낼 수 있다. 결과적으로 크기 기반 주파수 기술자(Magnitude-based Frequency Descriptor)는 질감과 반복적 패턴을 효과적으로 특성화할 수 있지만, 개별 객체(Individual Object)의 정확한 위치와 배열을 보존하지 못할 수 있다.

일반적으로 직류 성분(DC Component)이라고 하는 영주파수 계수(Zero-frequency Coefficient)는 이미지의 일정한 강도 기여분(Constant Intensity Contribution)을 나타낸다. 표준 비정규화 순방향 이산 푸리에 변환 규약(Standard Unnormalized Forward DFT Convention)에서 이러한 계수는 모든 픽셀 강도의 합(Sum of Pixel Intensities)과 동일하다. 이를 전체 픽셀 개수(Total Number of Pixels)로 나누면 평균 이미지 강도(Mean Image Intensity)가 생성되며, 이를 통해 주파수 영역 분석은 1차 통계적 이미지 측정(First-order Statistical Image Measurement)과 직접적으로 연결된다.

푸리에 계수는 일반적으로 영주파수 구성 요소(Zero-frequency Component)가 주파수 표현(Frequency Representation)의 중심에 나타나도록 재배열된다. 고속 푸리에 변환 이동(FFT Shift)을 통해 빈번하게 구현되는 이러한 연산은 낮은 주파수를 중심 근처에 배치하고 점진적으로 높은 주파수를 외부 영역(Outer Region)에 배치한다. 이러한 재배열(Rearrangement)은 주파수 분포(Frequency Distribution)의 해석과 주파수 영역 필터링 마스크(Frequency-domain Filtering Mask)의 구성을 단순화한다.

실수값 입력 이미지(Real-valued Input Image)의 경우 푸리에 계수는 켤레 대칭성(Conjugate Symmetry)을 나타낸다. 서로 반대되는 주파수 좌표(Opposite Frequency Coordinate)에 위치한 주파수 구성 요소는 동일한 크기(Equal Magnitude)와 켤레 복소수값(Conjugate Complex Value)을 가진다. 이러한 수학적 특성(Mathematical Property)은 푸리에 표현 내부에 포함된 독립적인 정보(Independent Information)의 양을 감소시키며, 특수화된 실수값 FFT 구현(Specialized Real-valued FFT Implementation)을 통해 더욱 효율적인 저장 및 계산(Storage and Computation)을 가능하게 한다.

주파수 영역 필터링(Frequency-domain Filtering)은 역변환(Inverse Transform)을 통해 이미지를 복원하기 전에 선택된 푸리에 계수(Selected Fourier Coefficient)를 수정한다. 저역 통과 필터링(Low-pass Filtering)은 고주파 구성 요소를 억제하는 반면, 고역 통과 필터링(High-pass Filtering)은 저주파 구성 요소를 억제한다. 대역 통과 필터링(Band-pass Filtering)은 선택된 주파수 범위(Selected Frequency Range)를 유지하며, 노치 필터링(Notch Filtering)은 반복적 간섭(Repetitive Interference) 또는 주기적 잡음(Periodic Noise)과 연관된 특정 주파수 구성 요소를 감쇠시킨다.

합성곱 정리(Convolution Theorem)는 공간 영역 합성곱(Spatial-domain Convolution)과 주파수 영역 곱셈(Frequency-domain Multiplication) 사이의 중요한 관계를 확립한다. 적절한 경계 조건(Boundary Condition)과 패딩 조건(Padding Condition)에서 이미지와 필터의 합성곱은 각각의 푸리에 변환 결과를 곱하는 연산에 대응한다. 이러한 관계는 대규모 이미지와 큰 합성곱 커널(Large Convolutional Kernel)을 처리할 때 계산적 이점(Computational Advantage)을 제공할 수 있지만, 변환 오버헤드(Transform Overhead) 역시 고려해야 한다.

이산 푸리에 분석(Discrete Fourier Analysis)은 유한 신호(Finite Signal)가 주기적으로 확장(Periodic Extension)된 것으로 암묵적으로 간주한다. 따라서 서로 반대되는 이미지 경계(Opposite Image Boundary) 사이의 불연속성(Discontinuity)은 인위적인 주파수 구성 요소(Artificial Frequency Component)와 스펙트럼 누설(Spectral Leakage)을 발생시킬 수 있다. 윈도우 함수(Windowing Function), 적절한 경계 확장(Boundary Extension), 적절한 제로 패딩(Zero Padding)은 이러한 영향을 관리하는 데 도움이 될 수 있지만, 각각의 기법은 결과적인 주파수 표현에 서로 다른 방식으로 영향을 미친다.

이산 코사인 변환(Discrete Cosine Transform, DCT)은 코사인 기저 함수(Cosine Basis Function)의 가중 조합(Weighted Combination)을 통해 유한 신호를 표현한다. 실수값 이미지에 대한 표준 이산 푸리에 변환 표현(Standard DFT Representation)과 달리, 이산 코사인 변환은 별도의 실수부와 허수부를 요구하지 않고 실수값 계수(Real-valued Coefficient)를 생성한다. 이러한 특성은 이미지 압축(Image Compression), 차원 축소(Dimensionality Reduction), 주파수 기반 특징 추출(Frequency-based Feature Extraction)에 특히 편리하다.

이산 코사인 변환에는 여러 수학적 변형(Mathematical Variant)이 존재하며, 그중 DCT-II는 이미지 처리(Image Processing)에서 특히 일반적으로 사용된다. 이러한 변환의 기저 함수(Basis Function)는 암묵적인 짝대칭 확장 경계 모델(Implicit Even-extension Boundary Model)에서 서로 다른 이산 공간 주파수(Discrete Spatial Frequency)에 대응한다. 적절한 역변환은 계수로부터 원본 신호(Original Signal)를 복원하며, 계수가 변경되지 않는 경우 수치적 오차(Numerical Error)를 제외하고 정확한 복원(Exact Reconstruction)이 가능하다.

2차원 이산 코사인 변환(Two-dimensional DCT)은 일반적으로 이미지 또는 이미지 블록(Image Block)의 수평 및 수직 차원(Horizontal and Vertical Dimension)을 따라 1차원 코사인 변환(One-dimensional Cosine Transform)을 적용함으로써 계산된다. 결과적인 계수 행렬(Coefficient Matrix)은 서로 다른 공간 주파수 조합(Spatial Frequency Combination)의 기여분을 포함한다. 좌측 상단 계수(Upper-left Coefficient)는 직류 성분을 나타내며, 어느 한 축을 따라 더욱 멀리 위치한 계수는 점진적으로 더욱 높은 주파수를 나타낸다.

이산 코사인 변환의 가장 중요한 특성 중 하나는 에너지 집중 능력(Energy Compaction Capability)이다. 자연 이미지는 인접 픽셀(Neighboring Pixel) 사이에서 강한 상관관계(Strong Correlation)를 나타내는 경우가 많으므로 신호 에너지(Signal Energy)의 상당 부분이 비교적 적은 개수의 저주파 DCT 계수(Low-frequency DCT Coefficient)에 집중된다. 이러한 특성은 원본 시각적 정보(Original Visual Information)의 상당 부분을 유지하면서 압축된 표현(Compact Representation)을 가능하게 한다.

JPEG 이미지 압축(JPEG Image Compression)은 이산 코사인 변환의 잘 알려진 실제 응용 사례(Practical Application)를 제공한다. 전통적인 JPEG 부호화(JPEG Encoding)는 이미지 구성 요소(Image Component)를 일반적으로 8×8픽셀 크기의 블록(Block)으로 분할하고 각각의 블록에 2차원 이산 코사인 변환을 적용한다. 결과적인 계수는 양자화(Quantization) 및 부호화(Encoding)되며, 이를 통해 상대적으로 중요도가 낮은 정보(Less Important Information)를 선택적으로 손실시켜 저장 공간 요구량(Storage Requirement)을 상당히 감소시킬 수 있다.

양자화(Quantization)는 주파수 계수(Frequency Coefficient)를 이산적인 수준(Discrete Level)으로 매핑(Mapping)함으로써 수치 정밀도(Numerical Precision)를 감소시킨다. 이미지 압축에서 고주파 DCT 계수(High-frequency DCT Coefficient)는 저주파 계수보다 더욱 강하게 양자화되는 경우가 많다. 그러나 과도한 양자화(Excessive Quantization)는 블록 아티팩트(Blocking Artifact), 링잉 효과(Ringing Effect), 미세한 시각적 세부 정보(Fine Visual Detail)의 손실을 발생시킬 수 있으며, 이는 후속 컴퓨터 비전 작업(Subsequent Computer Vision Task)에 영향을 미칠 가능성이 있다.

블록 기반 이산 코사인 변환 분석(Block-based DCT Analysis)은 이미지 압축과 독립적으로 사용될 수도 있다. 이미지를 지역적 영역(Local Region)으로 분할하고 각각의 영역에 대한 주파수 계수를 계산함으로써 컴퓨터 비전 시스템(Computer Vision System)은 지역화된 질감 특성(Localized Texture Property)을 특성화할 수 있다. 이러한 접근 방식은 부분적인 공간적 지역화(Partial Spatial Localization)를 제공하지만, 결과적인 기술자(Descriptor)는 블록 크기(Block Dimension), 정렬(Alignment), 경계 특성(Boundary Characteristic)에 의존한다.

고속 푸리에 변환과 이산 코사인 변환은 수학적 표현(Mathematical Representation), 경계 가정(Boundary Assumption), 실제 응용 분야(Practical Application)에서 차이를 나타낸다. 푸리에 분석은 명시적인 크기 및 위상 정보(Explicit Magnitude and Phase Information)를 제공하며, 주기적 구조(Periodic Structure)의 식별과 주파수 영역 필터링의 수행에 특히 유용하다. 이산 코사인 변환은 실수값 표현(Real-valued Representation)과 에너지 집중(Energy Compaction)을 강조하므로 압축 및 압축된 특징 구성(Compact Feature Construction)에 특히 적합하다.

주파수 영역 질감 기술자(Frequency-domain Texture Descriptor)는 푸리에 크기(Fourier Magnitude) 또는 DCT 계수에 대한 통계적 측정값(Statistical Measurement)을 계산함으로써 구성될 수 있다. 일반적인 측정값에는 평균 크기(Mean Magnitude), 분산(Variance), 스펙트럼 에너지(Spectral Energy), 선택된 주파수 대역(Selected Frequency Band)에 포함된 상대적 에너지(Relative Energy)가 포함된다. 이러한 측정값을 결합하면 질감 분류(Texture Classification), 재료 인식(Material Recognition), 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)에 적합한 특징 벡터(Feature Vector)가 생성된다.

방사형 주파수 분석(Radial Frequency Analysis)은 영주파수 구성 요소로부터의 거리(Distance)에 따라 스펙트럼 에너지가 어떻게 분포하는지를 조사한다. 동심원 형태의 주파수 대역(Concentric Frequency Band) 내부에서 푸리에 크기 또는 크기의 제곱(Squared Magnitude)을 집계(Aggregation)하면 거친 구조(Coarse Structure)와 미세한 구조(Fine Structure)의 상대적 기여도(Relative Contribution)를 특성화하는 기술자가 생성된다. 적절한 표본 추출 조건(Sampling Condition)에서 방사형 집계(Radial Aggregation)는 이미지 회전(Image Rotation)에 대한 민감도(Sensitivity)를 감소시킬 수도 있다.

방향성 주파수 분석(Directional Frequency Analysis)은 주파수 영역의 각도 영역(Angular Region)에 걸친 스펙트럼 에너지의 분포를 조사한다. 반복적인 방향성 구조(Repetitive Directional Structure)는 선호 공간 주파수 방향(Preferred Spatial Frequency Direction)과 연관된 집중된 스펙트럼 응답(Concentrated Spectral Response)을 빈번하게 생성한다. 이러한 응답의 방향은 일반적으로 공간 영역 이미지(Spatial-domain Image) 내부에 나타나는 해당 줄무늬(Stripe), 섬유(Fiber), 홈(Groove)의 방향과 수직이다.

적절한 기술자가 선택되는 경우 주파수 영역 표현(Frequency-domain Representation)은 유용한 강건성 특성(Robustness Property)을 제공할 수 있다. 예를 들어 원형 공간 평행 이동(Circular Spatial Translation)은 크기가 아닌 위상을 수정하기 때문에 푸리에 크기 스펙트럼은 이러한 평행 이동에 대해 불변성(Invariance)을 가진다. 그러나 잘라내기(Cropping) 또는 경계 변화(Boundary Change)를 포함하는 일반적인 이미지 평행 이동(Image Translation)은 반드시 크기 스펙트럼을 보존하지는 않으며, 스케일 또는 회전 불변성(Scale or Rotation Invariance)을 확보하려면 추가적인 처리(Additional Processing)가 필요하다.

전역 푸리에 및 코사인 변환(Global Fourier and Cosine Transform)은 특정 주파수 구성 요소의 공간적 위치(Spatial Location)에 대한 제한적인 직접 정보를 제공한다. 윈도우 기반 푸리에 분석(Windowed Fourier Analysis), 블록 기반 이산 코사인 변환(Block-based DCT), 가보르 필터링(Gabor Filtering), 웨이블릿 변환(Wavelet Transform)을 포함하는 지역화된 접근 방식(Localized Approach)은 공간적으로 제한된 표현(Spatially Restricted Representation)을 통해 이러한 한계(Limitation)를 해결한다. 이러한 방법은 주파수 선택성(Frequency Selectivity), 공간적 지역화(Spatial Localization), 계산 효율성(Computational Efficiency) 사이의 상호 보완적 관계(Complementary Relationship)를 확립한다.

실제 구현(Practical Implementation)에서는 이미지 해상도(Image Resolution), 표본 추출 주파수(Sampling Frequency), 수치 정밀도, 정규화 규약(Normalization Convention)을 고려해야 한다. 나이퀴스트 한계(Nyquist Limit)에 접근하는 공간 주파수는 에일리어싱(Aliasing)의 영향을 받을 수 있으며, 특히 적절한 안티에일리어싱 필터링(Anti-aliasing Filtering) 없이 이미지가 다운샘플링(Downsampling)된 경우 이러한 문제가 발생할 수 있다. 서로 다른 이미지 또는 데이터셋(Dataset)에 걸쳐 주파수 영역 측정값을 비교할 때는 일관된 전처리(Consistent Preprocessing)와 변환 정규화(Transform Normalization)가 필수적이다.

NumPy, SciPy, OpenCV와 같은 파이썬 라이브러리(Python Library)는 푸리에 변환과 코사인 변환을 구현하기 위한 효율적인 함수(Efficient Function)를 제공한다. NumPy는 다차원 FFT 연산(Multidimensional FFT Operation)을 지원하며, SciPy는 구성 가능한 정규화(Configurable Normalization)를 포함하는 FFT 및 DCT 함수를 제공하고, OpenCV는 최적화된 이미지 지향 변환 연산(Optimized Image-oriented Transform Operation)을 제공한다. 신뢰할 수 있는 구현(Reliable Implementation)을 위해서는 일관된 계수 순서(Coefficient Ordering), 데이터 유형(Data Type), 변환 차원(Transform Dimension), 역변환 규약(Inverse-transform Convention)이 필요하다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 주파수 영역 분석은 표면 검사(Surface Inspection), 주기적 결함 검출(Periodic Defect Detection), 재료 특성화(Material Characterization), 제조 품질 평가(Manufacturing Quality Assessment)를 지원할 수 있다. 반복적인 기계 가공 흔적(Repetitive Machining Mark), 직조 구조(Woven Structure), 규칙적인 표면 패턴(Regular Surface Pattern)은 특징적인 스펙트럼 시그니처(Distinctive Spectral Signature)를 빈번하게 생성한다. 이상(Abnormality)은 예상하지 못한 주파수 구성 요소(Unexpected Frequency Component)를 도입하거나 정상적인 스펙트럼 에너지 분포(Normal Spectral Energy Distribution)를 방해함으로써 이러한 시그니처를 변화시킬 수 있다.

주파수 영역 기법(Frequency-domain Technique)은 영상 획득 품질(Image Acquisition Quality)을 평가하는 데에도 유용하다. 초점 흐림(Defocus)과 모션 블러(Motion Blur)는 고주파 정보를 감쇠시키거나 재분배할 수 있는 반면, 주기적 전자 간섭(Periodic Electronic Interference)은 집중된 스펙트럼 피크(Concentrated Spectral Peak)를 발생시킬 수 있다. 이러한 특성을 분석하면 카메라 구성(Camera Configuration), 광학 시스템 평가(Optical System Evaluation), 이미지 전처리(Image Preprocessing)를 지원할 수 있지만, 스펙트럼 측정값(Spectral Measurement)만으로는 근본적인 원인(Underlying Cause)을 유일하게 식별하지 못할 수 있다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 주로 학습된 공간 영역 필터(Learned Spatial-domain Filter)를 통해 이미지를 처리하지만, 이러한 연산은 주파수 영역 원리(Frequency-domain Principle)와 밀접하게 관련된다. 합성곱 커널(Convolutional Kernel)은 주파수 선택적 특성(Frequency-selective Characteristic)을 나타내며, 연속적인 다운샘플링 연산(Successive Downsampling Operation)은 특징 맵(Feature Map) 내부에 유지되는 주파수 정보(Frequency Information)에 영향을 미친다. 이러한 관계를 이해하면 아키텍처 설계(Architecture Design)와 학습된 시각적 표현(Learned Visual Representation)의 해석을 지원할 수 있다.

하이브리드 컴퓨터 비전 아키텍처(Hybrid Computer Vision Architecture)는 푸리에 스펙트럼(Fourier Spectrum), DCT 계수, 주파수 대역 에너지 측정값(Frequency-band Energy Measurement)을 신경망(Neural Network)에 대한 상호 보완적 입력(Complementary Input)으로 통합할 수 있다. 주파수 영역 특징(Frequency-domain Feature)은 질감의 주기성(Texture Periodicity), 이미지 품질 저하(Image Degradation), 구조적 불규칙성(Structural Irregularity)에 대한 명시적인 정보(Explicit Information)를 제공할 수 있다. 유용한 주파수 특성은 응용 분야와 학습 데이터(Training Data)에 크게 의존하므로 이러한 접근 방식의 효과성(Effectiveness)은 공간 영역 기준 모델(Spatial-domain Baseline)과 비교하여 평가되어야 한다.

궁극적으로 고속 푸리에 변환(Fast Fourier Transform), 이산 코사인 변환(Discrete Cosine Transform), 주파수 영역 비전(Frequency-domain Vision)은 디지털 이미지의 스펙트럼 구성(Spectral Composition)을 이해하기 위한 체계적인 프레임워크(Systematic Framework)를 제공한다. 주파수 분해(Frequency Decomposition), 계수 분석(Coefficient Analysis), 필터링(Filtering), 통계적 특징 추출(Statistical Feature Extraction), 역변환 복원(Inverse Reconstruction)의 결합은 고전적 컴퓨터 비전(Classical Computer Vision)과 현대 주파수 인식형 시각 표현 학습(Modern Frequency-aware Visual Representation Learning)을 위한 중요한 기반(Foundation)을 확립한다.

## 02.22 Bandpass and Frequency Filtering

![](images/image24.png){width="7.268055555555556in" height="7.268055555555556in"}

대역 통과 및 주파수 필터링(Bandpass and Frequency Filtering)은 공간 주파수(Spatial Frequency)에 따라 이미지 구성 요소(Image Component)를 선택적으로 보존하거나 억제하는 고전적 컴퓨터 비전(Classical Computer Vision)의 기본적인 기법(Fundamental Technique)이다. 이미지 내부에 유지되는 주파수 정보(Frequency Information)를 제어함으로써 이러한 기법은 잡음 감소(Noise Reduction), 구조적 향상(Structural Enhancement), 질감 특성화(Texture Characterization), 특정 공간 스케일(Spatial Scale)과 연관된 시각적 특징(Visual Feature)의 추출을 가능하게 한다.

디지털 이미지(Digital Image)는 공간 좌표(Spatial Coordinate)에 따라 서로 다른 비율로 발생하는 강도 변화(Intensity Variation)를 설명하는 공간 주파수 구성 요소(Spatial Frequency Component)를 포함한다. 저주파 구성 요소(Low-frequency Component)는 일반적으로 평활한 강도 분포(Smooth Intensity Distribution), 점진적인 조명 변화(Gradual Illumination Change), 넓은 구조적 패턴(Broad Structural Pattern)을 나타낸다. 고주파 구성 요소(High-frequency Component)는 급격한 강도 전이(Rapid Intensity Transition), 미세한 질감(Fine Texture), 경계(Edge), 특정 형태의 잡음(Noise)을 설명한다. 중간 주파수(Intermediate Frequency)는 특징적인 객체 및 재료 구조(Characteristic Object and Material Structure)를 나타내는 경우가 많다.

주파수 필터링(Frequency Filtering)은 결과적인 이미지 표현(Image Representation)에 대한 이러한 구성 요소의 상대적 기여도(Relative Contribution)를 수정함으로써 작동한다. 이러한 연산(Operation)은 합성곱(Convolution)을 통해 공간 영역(Spatial Domain)에서 직접 수행되거나 계수 곱셈(Coefficient Multiplication)을 통해 주파수 영역(Frequency Domain)에서 수행될 수 있다. 두 접근 방식은 수학적으로 서로 관련되어 있지만, 계산 특성(Computational Characteristic), 경계 조건(Boundary Condition), 구현 요구 사항(Implementation Requirement)은 서로 다를 수 있다.

저역 통과 필터링(Low-pass Filtering)은 선택된 차단 주파수(Cutoff Frequency)보다 낮은 주파수 구성 요소를 보존하면서 고주파 정보를 감쇠(Attenuation)시킨다. 이러한 연산은 일반적으로 이미지 평활화(Image Smoothing), 잡음 감소, 느리게 변화하는 배경 구조(Slowly Varying Background Structure)의 추출에 사용된다. 그러나 과도한 저역 통과 필터링(Excessive Low-pass Filtering)은 중요한 경계와 미세한 구조적 세부 정보(Fine Structural Detail)를 제거할 수 있으며, 후속 컴퓨터 비전 작업(Subsequent Computer Vision Task)에 사용 가능한 판별적 정보(Discriminative Information)를 감소시킨다.

고역 통과 필터링(High-pass Filtering)은 느리게 변화하는 강도 정보를 억제하면서 상대적으로 높은 주파수 구성 요소를 보존한다. 이러한 연산은 경계, 미세한 질감, 작은 불연속성(Small Discontinuity), 지역화된 구조적 변화(Localized Structural Variation)를 강조한다. 고역 통과 필터링은 중요한 세부 정보(Important Detail)의 가시성(Visibility)을 향상시킬 수 있지만, 고주파 잡음(High-frequency Noise)도 증폭(Amplification)시킬 수 있다. 따라서 이러한 기법의 효과성(Effectiveness)은 원하는 이미지 구조와 불필요한 신호 구성 요소(Unwanted Signal Component) 사이의 관계에 의존한다.

대역 통과 필터링(Bandpass Filtering)은 중간 범위의 공간 주파수(Intermediate Range of Spatial Frequency)를 보존하기 위해 저주파 감쇠(Low-frequency Attenuation)와 고주파 감쇠(High-frequency Attenuation)를 결합한다. 대역 통과 필터(Bandpass Filter)는 일반적으로 하한 차단 주파수(Lower Cutoff Frequency)와 상한 차단 주파수(Upper Cutoff Frequency)에 의해 특성화된다. 선택된 주파수 구간(Frequency Interval) 내부에 위치한 구성 요소는 유지되거나 강조되는 반면, 이러한 구간 외부에 위치한 구성 요소는 필터의 주파수 응답(Frequency Response)에 따라 감쇠된다.

대역 통과 필터링의 주요 장점(Primary Advantage)은 특정 특징적 공간 크기(Characteristic Spatial Dimension)와 연관된 구조를 분리할 수 있는 능력이다. 예를 들어 중간 공간 주파수(Intermediate Spatial Frequency)를 보존하도록 구성된 필터는 매우 미세한 센서 잡음(Fine Sensor Noise)을 감소시키면서 점진적인 조명 변화를 억제할 수 있다. 결과적인 표현은 선택된 스케일 범위(Selected Scale Range) 내부에서 발생하는 반복적 표면 패턴(Repetitive Surface Pattern), 기계 가공 흔적(Machining Mark), 섬유(Fiber), 결함(Defect)을 강조할 수 있다.

공간 주파수와 파장(Wavelength) 사이의 관계는 대역 통과 필터 매개변수(Bandpass Filter Parameter)를 선택하기 위한 실용적인 기반(Practical Foundation)을 제공한다. 공간 주파수는 파장과 반비례(Inversely Proportional)하며, 이는 짧은 파장(Short Wavelength)이 더욱 미세한 반복적 구조(Finer Repetitive Structure)에 대응한다는 것을 의미한다. 따라서 컴퓨터 비전 시스템(Computer Vision System)이 분석해야 하는 시각적 구조(Visual Structure)의 근사적인 공간 크기(Approximate Spatial Dimension) 또는 반복 간격(Repetition Interval)에 따라 주파수 구간을 선택할 수 있다.

주파수 영역 필터링(Frequency-domain Filtering)은 일반적으로 고속 푸리에 변환(Fast Fourier Transform, FFT)을 통해 효율적으로 계산되는 2차원 이산 푸리에 변환(Two-dimensional Discrete Fourier Transform, DFT)을 사용하여 입력 이미지(Input Image)를 변환하는 과정으로 시작된다. 결과적인 복소수값 주파수 계수(Complex-valued Frequency Coefficient)는 이미지의 공간 주파수 구성(Spatial Frequency Composition)을 나타낸다. 이후 이미지 복원(Image Reconstruction) 과정에서 개별 주파수 구성 요소의 기여도를 제어하기 위한 필터링 마스크(Filtering Mask)가 구성된다.

주파수 영역 필터링 마스크(Frequency-domain Filtering Mask)는 각각의 주파수 좌표(Frequency Coordinate)에 이득값(Gain Value)을 할당한다. 1의 이득값은 해당 계수를 보존하는 반면, 0의 이득값은 해당 계수를 완전히 제거한다. 중간 이득값(Intermediate Gain Value)은 부분적인 감쇠(Partial Attenuation)를 발생시킨다. 푸리에 표현(Fourier Representation)에 이러한 마스크를 곱하면 양의 이득값(Positive Gain Value)이 적용된 구성 요소의 위상 관계(Phase Relationship)를 유지하면서 이미지의 주파수 구성을 수정할 수 있다.

방사형 주파수 필터링(Radial Frequency Filtering)은 영주파수 구성 요소(Zero-frequency Component)로부터 각각의 주파수 좌표까지의 거리에 따라 마스크를 구성한다. 적절한 주파수 재배열(Frequency Rearrangement) 이후 저주파 구성 요소는 표현의 중심 근처에 나타나는 반면, 고주파 구성 요소는 중심으로부터 더욱 멀리 나타난다. 따라서 방사형 대역 통과 필터(Radial Bandpass Filter)는 선택된 공간 주파수 범위를 보존하는 고리 형태의 주파수 영역(Annular Frequency Region)을 생성한다.

방사형 주파수 거리(Radial Frequency Distance)를 해석하려면 수평 및 수직 주파수 축(Horizontal and Vertical Frequency Axis)에 대한 일관된 정규화(Consistent Normalization)가 필요하다. 이러한 축 사이에서 이미지 크기(Image Dimension) 또는 물리적 픽셀 간격(Physical Pixel Spacing)이 서로 다른 경우, 원시 계수 거리(Raw Coefficient Distance)는 동등한 물리적 공간 주파수(Equivalent Physical Spatial Frequency)에 직접적으로 대응하지 않을 수 있다. 적절한 주파수 좌표 구성(Frequency Coordinate Construction)은 결과적인 필터가 의도된 공간 스케일과 방향성 특성(Directional Characteristic)을 가지도록 보장한다.

이상적 주파수 필터(Ideal Frequency Filter)는 보존되는 주파수 구성 요소와 억제되는 주파수 구성 요소 사이에서 급격한 전이(Abrupt Transition)를 사용한다. 이상적 대역 통과 필터(Ideal Bandpass Filter)는 선택된 구간 내부의 주파수에 단위 이득(Unit Gain)을 할당하고, 해당 구간 외부의 주파수에는 영 이득(Zero Gain)을 할당한다. 이러한 설계는 정밀한 수학적 주파수 분리(Mathematical Frequency Separation)를 제공하지만, 급격한 스펙트럼 불연속성(Spectral Discontinuity)은 복원된 공간 영역 이미지(Spatial-domain Image)에서 진동성 아티팩트(Oscillatory Artifact)와 링잉 효과(Ringing Effect)를 발생시킬 수 있다.

버터워스 필터(Butterworth Filter)는 구성 가능한 필터 차수(Configurable Filter Order)를 통해 통과 대역(Passband)과 저지 대역(Stopband) 사이에서 더욱 부드러운 전이(Smooth Transition)를 제공한다. 낮은 차수의 버터워스 필터(Lower-order Butterworth Filter)는 점진적인 주파수 감쇠(Gradual Frequency Attenuation)를 생성하는 반면, 높은 차수의 필터(Higher-order Filter)는 이상적 필터링 동작(Ideal Filtering Behavior)에 접근하는 더욱 급격한 전이를 생성한다. 필터 차수의 선택은 주파수 선택성(Frequency Selectivity), 공간 영역 아티팩트(Spatial-domain Artifact), 구조적 보존(Structural Preservation), 불필요한 주파수 구성 요소에 대한 민감도(Sensitivity) 사이의 균형을 고려하는 과정이다.

가우시안 주파수 필터(Gaussian Frequency Filter)는 서로 다른 공간 주파수의 기여도를 제어하기 위해 부드러운 지수적 감쇠(Smooth Exponential Attenuation)를 사용한다. 가우시안 저역 통과 응답(Gaussian Low-pass Response)과 고역 통과 응답(Gaussian High-pass Response)을 결합하여 부드러운 대역 통과 필터(Smooth Bandpass Filter)를 구성할 수 있다. 이러한 필터의 점진적인 주파수 전이(Gradual Frequency Transition)는 일반적으로 급격한 전이를 가진 이상적 필터와 비교하여 링잉 아티팩트(Ringing Artifact)를 감소시키므로 안정적인 공간 영역 응답(Stable Spatial-domain Response)과 부드러운 구조적 향상(Smooth Structural Enhancement)이 요구되는 경우 특히 유용하다.

대역 통과 필터링은 일반적으로 DoG로 약칭되는 가우시안 차분(Difference of Gaussians, DoG)을 통해 구현될 수도 있다. 이러한 기법은 서로 다른 두 공간 스케일에서 수행된 가우시안 평활화 연산(Gaussian Smoothing Operation)의 결과를 서로 차감한다. 느리게 변화하는 구성 요소는 대부분 상쇄(Cancellation)되는 반면, 중간 스케일(Intermediate Scale)과 연관된 구조는 더욱 강한 응답을 생성한다. 이러한 방법은 특정 대역 통과 필터링 연산에 대한 효율적인 공간 영역 근사화(Efficient Spatial-domain Approximation)를 제공한다.

가우시안 차분은 가우시안 평활화(Gaussian Smoothing)와 2차 공간 미분(Second-order Spatial Differentiation)을 결합하는 가우시안 라플라시안(Laplacian of Gaussian, LoG)과 밀접하게 관련된다. 적절한 스케일 관계(Scale Relationship)와 정규화(Normalization) 조건에서 가우시안 차분은 스케일 정규화된 가우시안 라플라시안(Scale-normalized Laplacian of Gaussian)을 근사화한다. 이러한 연산자(Operator)는 블롭 형태의 구조(Blob-like Structure), 지역화된 강도 변화(Localized Intensity Variation), 특징적 공간 스케일과 연관된 특징을 검출하는 데 유용하다.

대역 저지 필터링(Band-stop Filtering)은 선택된 주파수 구간을 감쇠시키면서 해당 구간 외부의 주파수를 보존함으로써 대역 통과 필터링에 대한 상호 보완적 연산(Complementary Operation)을 수행한다. 이러한 기법은 불필요한 신호 구성 요소가 구별 가능한 주파수 범위(Distinguishable Frequency Range)를 차지하는 경우 유용하다. 예를 들어 이미지 내부의 모든 저주파 또는 고주파 정보를 억제하지 않고도 반복적 간섭(Repetitive Interference)이나 불필요한 표면 패턴(Unwanted Surface Pattern)을 감소시킬 수 있다.

노치 필터링(Notch Filtering)은 선택된 주파수 좌표 또는 해당 좌표 주변의 작은 이웃 영역(Small Neighborhood)을 감쇠시킴으로써 더욱 지역화된 형태의 주파수 제거(Localized Frequency Rejection)를 제공한다. 주기적 잡음(Periodic Noise)은 푸리에 크기 스펙트럼(Fourier Magnitude Spectrum) 내부에서 집중된 피크(Concentrated Peak)를 빈번하게 생성한다. 신중하게 배치된 노치 필터(Notch Filter)는 나머지 이미지 정보의 상당 부분을 보존하면서 이러한 피크를 억제할 수 있으며, 특히 간섭 주파수(Interference Frequency)가 의미 있는 구조적 구성 요소(Meaningful Structural Component)와 충분히 분리되어 있는 경우 효과적이다.

실수값 이미지(Real-valued Image)의 경우 주파수 영역 마스크(Frequency-domain Mask)는 일반적으로 푸리에 표현의 켤레 대칭성(Conjugate Symmetry)을 보존해야 한다. 특정 비영 주파수(Nonzero Frequency)를 대상으로 하는 노치 필터는 일반적으로 반대편 주파수 좌표(Opposite Frequency Coordinate)에 대응하는 노치(Corresponding Notch)를 필요로 한다. 이러한 대칭성(Symmetry)을 유지하면 무시할 수 있는 수준의 수치적 오차(Numerical Error)를 제외하고 역 푸리에 변환(Inverse Fourier Transform)이 실수값 필터링 이미지(Real-valued Filtered Image)를 생성하도록 보장할 수 있다.

방향성 주파수 필터링(Directional Frequency Filtering)은 특정 공간 주파수 방향(Spatial Frequency Orientation)과 연관된 구성 요소를 선택적으로 보존함으로써 전통적인 방사형 필터링(Conventional Radial Filtering)을 확장한다. 방향성 대역 통과 필터(Directional Bandpass Filter)는 고리 형태의 영역 내부에 존재하는 모든 주파수를 유지하는 대신, 보존되는 구성 요소를 선택된 각도 영역(Selected Angular Region)으로 제한한다. 이러한 접근 방식은 방향성 질감(Directional Texture), 정렬된 섬유(Aligned Fiber), 반복적인 홈(Repetitive Groove), 기타 비등방성 시각 구조(Anisotropic Visual Structure)의 추출을 가능하게 한다.

가보르 필터(Gabor Filter)는 사인파 반송파 함수(Sinusoidal Carrier Function)와 가우시안 공간 포락선(Gaussian Spatial Envelope)을 결합함으로써 방향성 대역 통과 필터링의 지역화된 구현(Localized Implementation)을 제공한다. 이러한 필터의 선호 주파수(Preferred Frequency)와 방향(Orientation)은 실제 설계 제약 조건(Practical Design Constraint) 내부에서 독립적으로 구성될 수 있다. 전역 푸리에 마스크(Global Fourier Mask)와 달리 가보르 필터는 지역화된 공간 정보(Localized Spatial Information)를 유지하므로 이미지 내부의 특정 위치에서 주파수 선택적 구조(Frequency-selective Structure)를 식별할 수 있다.

다중 대역 주파수 분석(Multi-band Frequency Analysis)은 이미지 정보를 상호 보완적인 주파수 범위(Complementary Frequency Range)로 분리하기 위해 여러 대역 통과 필터를 사용한다. 각각의 필터는 특정 공간 스케일과 연관된 구조를 강조하며, 주파수 선택적 응답 맵(Frequency-selective Response Map)의 집합을 생성한다. 이러한 표현은 시각적 패턴(Visual Pattern)이 단일 주파수 구간(Single Frequency Interval)을 통해 충분히 특성화될 수 없는 여러 구조적 구성 요소(Multiple Structural Component)를 포함하는 경우 유용하다.

주파수 대역폭(Frequency Bandwidth)의 선택은 개별 대역 통과 필터에 의해 포착되는 구조의 범위를 결정한다. 좁은 대역폭(Narrow Bandwidth)은 더욱 높은 주파수 선택성을 제공하지만 일반적으로 더욱 넓은 공간적 지지 영역(Broader Spatial Support)을 요구하는 반면, 넓은 대역폭(Wide Bandwidth)은 더욱 다양한 범위의 구조를 포착한다. 이러한 관계는 신호 및 이미지 처리(Signal and Image Processing)에서 공간적 지역화(Spatial Localization)와 주파수 해상도(Frequency Resolution) 사이에 존재하는 근본적인 상충 관계(Fundamental Trade-off)를 반영한다.

주파수 선택적 응답 맵은 통계적 집계(Statistical Aggregation)를 통해 수작업 특징 기술자(Handcrafted Feature Descriptor)로 변환될 수 있다. 평균 절대 응답(Mean Absolute Response), 분산(Variance), 평균 제곱 응답(Average Squared Response), 엔트로피(Entropy), 상대적 주파수 대역 에너지(Relative Frequency-band Energy)는 구조적 정보에 대한 정량적 측정값(Quantitative Measurement)을 제공한다. 여러 주파수 대역에 걸쳐 이러한 측정값을 결합하면 질감 분류(Texture Classification), 재료 인식(Material Recognition), 이상 검출(Anomaly Detection)에 적합한 특징 벡터(Feature Vector)가 생성된다.

지역적 주파수 필터링(Local Frequency Filtering)은 이미지 패치(Image Patch) 또는 이동 공간 윈도우(Moving Spatial Window) 내부에서 주파수 선택적 연산(Frequency-selective Operation)을 적용함으로써 전역 푸리에 분석(Global Fourier Analysis)의 제한적인 공간적 지역화 문제를 해결한다. 이러한 접근 방식은 주파수 구성의 지역적 차이(Regional Difference)를 식별할 수 있도록 한다. 작은 영역(Smaller Region)은 공간적 지역화를 향상시키지만 서로 가까운 주파수 구성 요소(Closely Spaced Frequency Component)를 구별하는 능력을 감소시키므로 윈도우 크기(Window Size)를 신중하게 선택해야 한다.

실제 주파수 필터링(Practical Frequency Filtering)에서는 이미지 경계(Image Boundary)와 유한 신호 표현(Finite Signal Representation)을 고려해야 한다. 이산 푸리에 변환은 주기적 확장(Periodic Extension)을 암묵적으로 가정하며, 이는 서로 반대되는 이미지 경계 사이에 인위적인 불연속성(Artificial Discontinuity)을 발생시킬 수 있다. 적절한 패딩(Padding), 대칭 확장(Symmetric Extension), 윈도우 처리(Windowing)는 경계 관련 아티팩트(Boundary-related Artifact)를 감소시키는 데 도움이 될 수 있지만, 이러한 연산 역시 결과적인 주파수 특성(Frequency Characteristic)에 영향을 미칠 수 있다.

역 푸리에 변환(Inverse Fourier Transform)은 수정된 주파수 계수(Modified Frequency Coefficient)를 다시 공간 영역 이미지로 변환한다. 대역 통과 필터링과 고역 통과 필터링은 일정한 강도 구성 요소(Constant Intensity Component)가 억제되었기 때문에 부호가 있는 강도값(Signed Intensity Value)을 생성하는 경우가 많다. 따라서 음수값(Negative Value)을 즉시 클리핑(Clipping)하거나 응답을 부호 없는 이미지 형식(Unsigned Image Format)으로 변환하는 대신, 후속 특징 추출(Subsequent Feature Extraction) 과정에서 부동소수점 표현(Floating-point Representation)을 유지해야 한다.

이미지 표본 추출(Image Sampling)과 해상도(Resolution)는 주파수 필터링 매개변수(Frequency Filtering Parameter)의 해석에 직접적인 영향을 미친다. 나이퀴스트 한계(Nyquist Limit)는 이상적인 표본 추출 조건(Ideal Sampling Condition)에서 에일리어싱(Aliasing) 없이 표현될 수 있는 가장 높은 공간 주파수(Highest Spatial Frequency)를 정의한다. 이러한 한계를 초과하는 주파수는 잘못된 저주파 패턴(Misleading Lower-frequency Pattern)으로 나타날 수 있다. 따라서 이미지 해상도를 감소시키거나 주파수 민감형 측정(Frequency-sensitive Measurement)을 수행하기 전에 적절한 안티에일리어싱 필터링(Anti-aliasing Filtering)을 적용하는 것이 필수적이다.

NumPy, SciPy, OpenCV와 같은 파이썬 라이브러리(Python Library)는 주파수 필터링을 구현하기 위한 실용적인 도구(Practical Tool)를 제공한다. 푸리에 기반 구현(Fourier-based Implementation)은 일반적으로 다차원 FFT 연산(Multidimensional FFT Operation), 주파수 좌표 생성(Frequency Coordinate Generation), 필터링 마스크 구성(Filtering Mask Construction), 계수 곱셈(Coefficient Multiplication), 역변환(Inverse Transformation)을 결합한다. 공간 영역 대안(Spatial-domain Alternative)은 가우시안 평활화, 합성곱 커널(Convolutional Kernel), 기타 사전에 정의된 주파수 선택적 연산자(Predefined Frequency-selective Operator)를 사용한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 대역 통과 필터링은 긁힘(Scratch), 균열(Crack), 표면 불규칙성(Surface Irregularity), 반복적 제조 결함(Repetitive Manufacturing Defect), 재료 불균일성(Material Inconsistency)의 검출을 지원할 수 있다. 예상 결함 크기(Expected Defect Dimension)에 따라 주파수 대역을 선택하면 관련 구조(Relevant Structure)와 배경 변화(Background Variation)의 분리 성능을 향상시킬 수 있다. 그러나 신뢰할 수 있는 성능(Reliable Performance)을 확보하기 위해서는 대표성 있는 영상 획득 조건(Representative Imaging Condition)과 재료 변화(Material Variation)에서 실험적 검증(Experimental Validation)을 수행해야 한다.

주파수 필터링은 광학적 흐림(Optical Blur), 모션 블러(Motion Blur), 센서 잡음(Sensor Noise), 주기적 간섭(Periodic Interference)이 공간 주파수 스펙트럼(Spatial Frequency Spectrum)의 서로 다른 부분에 영향을 미치기 때문에 영상 획득 시스템(Image Acquisition System)을 평가하는 데에도 유용하다. 주파수 대역 에너지 측정값(Frequency-band Energy Measurement)을 비교하면 이미지 품질 저하(Image Degradation)를 특성화하고 카메라 구성(Camera Configuration)을 지원할 수 있다. 그럼에도 불구하고 주파수 필터링은 영상 획득 과정에서 이미 손실된 구조적 정보(Structural Information)를 신뢰성 있게 복원할 수는 없다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 학습된 합성곱 커널(Learned Convolutional Kernel)을 통해 주파수 선택적 동작(Frequency-selective Behavior)을 나타낸다. 개별 필터(Individual Filter)는 학습 목표(Training Objective)와 데이터셋(Dataset)에 따라 저주파 구조(Low-frequency Structure), 고주파 세부 정보(High-frequency Detail), 중간 주파수 패턴(Intermediate-frequency Pattern)을 강조할 수 있다. 수작업 대역 통과 필터(Handcrafted Bandpass Filter)와 달리 학습된 CNN 필터(Learned CNN Filter)는 일반적으로 사전에 정의된 주파수 응답(Predefined Frequency Response)이나 명시적으로 지정된 차단 주파수(Explicitly Specified Cutoff Frequency)에 의해 제약되지 않는다.

하이브리드 컴퓨터 비전 아키텍처(Hybrid Computer Vision Architecture)는 대역 통과 필터링된 이미지(Bandpass-filtered Image)와 주파수 대역 응답 맵(Frequency-band Response Map)을 상호 보완적인 입력 채널(Complementary Input Channel)로 통합할 수 있다. 이러한 표현은 산업용 검사(Industrial Inspection)와 제한된 데이터 학습 환경(Limited-data Learning Environment)에서 특히 유용할 수 있는 명시적인 구조적 정보(Explicit Structural Information)를 제공한다. 이러한 표현의 기여도(Contribution)는 필터링되지 않은 입력(Unfiltered Input)과 전통적인 학습 기반 특징 추출 방법(Conventional Learned Feature Extraction Method)을 대상으로 한 통제된 비교(Controlled Comparison)를 통해 평가되어야 한다.

궁극적으로 대역 통과 및 주파수 필터링(Bandpass and Frequency Filtering)은 공간 주파수(Spatial Frequency), 특징적 스케일(Characteristic Scale), 방향성 구성(Directional Organization)에 따라 이미지 구조를 선택적으로 분석하기 위한 체계적인 프레임워크(Systematic Framework)를 제공한다. 스펙트럼 분해(Spectral Decomposition), 제어된 감쇠(Controlled Attenuation), 지역화된 필터링(Localized Filtering), 통계적 특징 추출(Statistical Feature Extraction), 구조적 향상(Structural Enhancement)의 결합은 고전적 컴퓨터 비전(Classical Computer Vision)과 현대 주파수 인식형 시각 표현 학습(Modern Frequency-aware Visual Representation Learning)을 위한 중요한 기반(Foundation)을 확립한다.

## 02.23 Gaussian Pyramid and Multi Scale Analysis [w/Code]

![](images/image25.png){width="7.268055555555556in" height="7.268055555555556in"}

가우시안 피라미드(Gaussian Pyramid)는 점진적으로 감소하는 공간 해상도(Spatial Resolution)에서 디지털 이미지(Digital Image)를 분석하기 위해 고전적 컴퓨터 비전(Classical Computer Vision)에서 사용되는 기본적인 다중 스케일 표현(Multi-scale Representation)이다. 가우시안 평활화(Gaussian Smoothing)와 체계적인 다운샘플링(Systematic Downsampling)을 결합함으로써 점진적으로 더욱 거친 구조적 정보(Coarse Structural Information)를 보존하는 이미지 계층 구조(Image Hierarchy)를 구성한다. 이러한 표현은 효율적인 특징 추출(Feature Extraction), 객체 검출(Object Detection), 이미지 정합(Image Registration), 계층적 시각 분석(Hierarchical Visual Analysis)을 지원한다.

디지털 이미지는 서로 다른 공간 스케일(Spatial Scale)에 걸쳐 분포된 의미 있는 구조(Meaningful Structure)를 포함하는 경우가 많다. 작은 객체(Small Object), 미세한 질감(Fine Texture), 좁은 경계(Narrow Edge)는 상대적으로 높은 공간 해상도를 요구하는 반면, 큰 객체(Large Object)와 넓은 구조적 패턴(Broad Structural Pattern)은 더욱 낮은 해상도에서도 분석할 수 있는 경우가 많다. 다중 스케일 분석(Multi-scale Analysis)은 단일 고정 해상도(Single Fixed Resolution)에 의존하는 대신 여러 상호 보완적 표현(Complementary Representation)을 통해 이미지 정보를 조사함으로써 이러한 변화에 대응한다.

가우시안 피라미드의 수학적 기반(Mathematical Foundation)은 가우시안 스케일 공간 이론(Gaussian Scale-space Theory)과 밀접하게 관련된다. 스케일 공간 이론(Scale-space Theory)은 서로 다른 표준편차(Standard Deviation)를 가진 가우시안 커널(Gaussian Kernel)을 사용하여 생성된 점진적으로 평활화된 이미지 집합(Family of Progressively Smoothed Images)을 통해 이미지를 표현한다. 표준편차를 증가시키면 점진적으로 더욱 미세한 공간적 세부 정보(Fine Spatial Detail)가 억제되며, 불필요한 진동성 응답(Oscillatory Response)을 발생시키지 않으면서 더욱 넓은 구조(Broader Structure)가 두드러지도록 한다.

가우시안 평활화는 커널 중심(Kernel Center)으로부터의 거리에 따라 계수(Coefficient)가 감소하는 가우시안 커널을 입력 이미지(Input Image)와 합성곱(Convolution)함으로써 수행된다. 일반적으로 시그마(Sigma)로 표기되는 표준편차는 평활화 연산(Smoothing Operation)의 공간적 범위(Spatial Extent)를 결정한다. 작은 시그마값(Small Sigma Value)은 상대적으로 미세한 이미지 세부 정보(Image Detail)를 보존하는 반면, 큰 시그마값(Large Sigma Value)은 더욱 넓은 공간적 이웃 영역(Spatial Neighborhood)에 걸쳐 고주파 구성 요소(High-frequency Component)를 억제한다.

가우시안 피라미드는 평활화(Smoothing)와 공간적 서브샘플링(Spatial Subsampling)을 결합함으로써 가우시안 스케일 공간 분석(Gaussian Scale-space Analysis)을 확장한다. 원본 이미지(Original Image)는 초기 피라미드 수준(Initial Pyramid Level)을 구성하며, 각각의 후속 수준(Subsequent Level)은 이전 수준(Preceding Level)을 평활화하고 다운샘플링함으로써 생성된다. 이러한 재귀적 과정(Recursive Process)은 공간 해상도가 감소하는 동시에 표현되는 구조의 유효 스케일(Effective Scale)이 점진적으로 증가하는 압축된 계층 구조(Compact Hierarchy)를 생성한다.

전통적인 가우시안 피라미드(Conventional Gaussian Pyramid)는 각각의 연속적인 수준(Successive Level)에서 이미지 너비(Image Width)와 높이(Image Height)를 절반으로 감소시키는 경우가 많다. 결과적으로 픽셀 개수(Number of Pixels)는 이전 수준의 약 4분의 1로 감소한다. 예를 들어 1024×1024픽셀 이미지는 512×512, 256×256, 128×128, 64×64픽셀의 해상도(Resolution)로 점진적으로 표현될 수 있다.

다운샘플링 이전의 가우시안 평활화는 적절한 저역 통과 필터링(Low-pass Filtering) 없이 공간 해상도를 감소시키면 에일리어싱 아티팩트(Aliasing Artifact)가 발생할 수 있기 때문에 필수적이다. 감소된 표본 추출 격자(Reduced Sampling Grid)의 나이퀴스트 한계(Nyquist Limit)를 초과하는 고주파 이미지 구성 요소(High-frequency Image Component)는 잘못된 저주파 패턴(Misleading Lower-frequency Pattern)으로 나타날 수 있다. 가우시안 필터링(Gaussian Filtering)은 서브샘플링 이전에 이러한 구성 요소를 감쇠(Attenuation)시킴으로써 결과적인 거친 스케일 표현(Coarse-scale Representation)의 신뢰성(Reliability)을 향상시킨다.

가우시안 피라미드는 후속 수준에 포함되는 픽셀의 개수가 점진적으로 감소하기 때문에 상당한 계산적 이점(Computational Advantage)을 제공한다. 두 공간 차원(Spatial Dimension)을 따라 해상도를 절반으로 감소시키는 이상적인 다운샘플링 조건(Ideal Downsampling Condition)에서 전체 피라미드 수준에 포함된 총 픽셀 개수(Total Number of Pixels)는 원본 이미지 크기의 3분의 4에 접근한다. 이러한 특성은 모든 분석 스케일(Analysis Scale)에 대해 별도의 전체 해상도 이미지(Full-resolution Image)를 요구하지 않으면서 효율적인 다중 해상도 처리(Multi-resolution Processing)를 가능하게 한다.

피라미드 수준의 유효 평활화 스케일(Effective Smoothing Scale)은 이전 수준에서 적용된 가우시안 필터(Gaussian Filter)와 누적된 다운샘플링 계수(Accumulated Downsampling Factor)에 의존한다. 연속적인 가우시안 평활화 연산(Successive Gaussian Smoothing Operation)이 동일한 공간 좌표계(Spatial Coordinate System)에서 표현되는 경우 가우시안 분산(Gaussian Variance)은 가산적 특성(Additive Property)을 가진다. 따라서 유효 표준편차(Effective Standard Deviation)는 지역적 필터 매개변수(Local Filter Parameter)에만 의존하는 것이 아니라 원본 이미지 해상도를 기준으로 해석되어야 한다.

피라미드 깊이(Pyramid Depth)의 선택은 이미지 크기(Image Dimension), 예상 객체 크기(Expected Object Size), 계산 요구 사항(Computational Requirement), 목표 컴퓨터 비전 작업(Intended Computer Vision Task)의 특성에 의존한다. 과도한 다운샘플링(Excessive Downsampling)은 중요한 구조(Important Structure)를 제거하거나 객체를 불충분한 개수의 픽셀로 축소할 수 있다. 반대로 불충분한 피라미드 수준(Insufficient Pyramid Level)은 대규모 패턴(Large-scale Pattern)과 객체 크기의 상당한 변화(Substantial Variation in Object Size)에 대한 효과적인 분석을 방해할 수 있다.

다중 스케일 특징 추출(Multi-scale Feature Extraction)은 서로 다른 피라미드 수준에서 이미지 처리 연산자(Image Processing Operator)를 독립적으로 적용한다. 경계 검출기(Edge Detector), 그래디언트 연산자(Gradient Operator), 질감 기술자(Texture Descriptor), 지역적 통계 필터(Local Statistical Filter)는 여러 해상도에서 동일한 명목상 커널 크기(Nominal Kernel Dimension)를 사용하여 평가될 수 있다. 각각의 피라미드 수준은 서로 다른 유효 공간 스케일(Effective Spatial Scale)에 대응하므로 이러한 연산은 원본 이미지의 점진적으로 더욱 넓은 영역에 걸쳐 구조적 정보(Structural Information)를 포착한다.

예를 들어 거친 피라미드 수준(Coarse Pyramid Level)에 적용된 3×3 경계 검출 커널(Edge Detection Kernel)은 전체 해상도에서 적용된 동일한 커널보다 원본 이미지의 상당히 넓은 유효 영역(Effective Region)에 걸쳐 강도 관계(Intensity Relationship)를 조사한다. 이러한 관계는 지나치게 큰 합성곱 커널(Large Convolutional Kernel)을 직접 구성하거나 전체 원본 이미지를 반복적으로 처리하지 않고도 유효 수용 영역(Effective Receptive Field)을 효율적으로 확장할 수 있도록 한다.

서로 다른 피라미드 수준에서 획득된 특징 응답(Feature Response)은 각각에 대응하는 공간 스케일을 기준으로 해석되어야 한다. 미분 기반 응답(Derivative-based Response)은 유사한 기본 구조(Underlying Structure)를 설명하는 경우에도 평활화 스케일(Smoothing Scale)이 변화함에 따라 응답 크기(Response Magnitude)가 달라질 수 있다. 스케일 정규화 미분(Scale-normalized Derivative)은 이러한 효과를 보상(Compensation)하며, 서로 다른 해상도에서 검출된 특징 사이의 더욱 의미 있는 비교(Meaningful Comparison)를 지원한다.

가우시안 차분(Difference of Gaussians, DoG)은 서로 다른 가우시안 표준편차(Gaussian Standard Deviation)를 사용하여 평활화된 이미지들을 서로 차감함으로써 상호 보완적 표현(Complementary Representation)을 제공한다. 이미지가 동일한 공간적 크기(Spatial Dimension)를 가지는 경우 이러한 차분(Difference)은 중간 스케일 범위(Intermediate Scale Range)에서 발생하는 구조를 강조한다. 이러한 연산은 대역 통과 필터(Bandpass Filter)로 동작하며, 적절한 스케일 관계(Scale Relationship)에서 스케일 정규화된 가우시안 라플라시안(Scale-normalized Laplacian of Gaussian)을 근사화할 수 있다.

라플라시안 피라미드(Laplacian Pyramid)는 연속적인 해상도 수준(Successive Resolution Level) 사이에서 손실되는 정보를 표현함으로써 가우시안 피라미드를 확장한다. 각각의 라플라시안 수준(Laplacian Level)은 더욱 거친 가우시안 이미지(Coarser Gaussian Image)를 이전 수준의 해상도로 확장(Expansion)한 후 이를 더욱 미세한 이미지(Finer Image)에서 차감함으로써 구성된다. 결과적인 잔차 맵(Residual Map)은 해당 거친 근사 표현(Coarse Approximation)으로 충분히 표현되지 않는 구조적 세부 정보(Structural Detail)를 포착한다.

가우시안 피라미드만 사용하는 경우와 달리, 라플라시안 피라미드는 계층적 이미지 복원(Hierarchical Image Reconstruction)에 필요한 상호 보완적인 세부 정보(Complementary Detail Information)를 명시적으로 유지한다. 가장 거친 가우시안 근사 표현(Coarsest Gaussian Approximation)에서 시작하여 연속적인 확장(Successive Expansion)과 잔차 덧셈(Residual Addition)을 수행하면, 해당 연산이 일관되게 적용되는 조건에서 원본 이미지를 복원할 수 있다. 이러한 표현은 이미지 블렌딩(Image Blending), 압축(Compression), 향상(Enhancement), 다중 스케일 특징 분석(Multi-scale Feature Analysis)에 광범위하게 적용될 수 있다.

이미지 피라미드(Image Pyramid)는 겉보기 크기(Apparent Size)가 상당히 변화하는 객체를 검출하기 위한 실용적인 프레임워크(Practical Framework)도 제공한다. 고정 크기 검출 윈도우(Fixed-size Detection Window)는 여러 피라미드 수준에서 평가될 수 있으며, 이를 통해 서로 다른 원본 크기(Original Dimension)를 가진 객체를 비교 가능한 상대적 스케일(Comparable Relative Scale)에서 조사할 수 있다. 고전적인 슬라이딩 윈도우 검출 시스템(Classical Sliding-window Detection System)은 관측 거리(Viewing Distance)와 객체 크기의 변화에 걸쳐 인식 성능(Recognition Performance)을 향상시키기 위해 이러한 전략을 빈번하게 사용한다.

이미지 정합(Image Registration)과 광학 흐름 추정(Optical Flow Estimation)에서 가우시안 피라미드는 거친 수준에서 미세한 수준으로 진행하는 처리 전략(Coarse-to-fine Processing Strategy)을 지원한다. 큰 공간적 변위(Large Spatial Displacement)는 해당 변위가 더욱 적은 개수의 픽셀을 차지하는 저해상도 이미지(Low-resolution Image)를 사용하여 초기 단계에서 추정된다. 이러한 추정값(Estimate)은 이후 더욱 미세한 피라미드 수준으로 전달되어 점진적으로 정제(Progressive Refinement)되며, 이를 통해 계산 효율성(Computational Efficiency)을 향상시키고 큰 초기 움직임(Large Initial Motion)과 관련된 어려움을 감소시킨다.

스케일 불변 특징 추출(Scale-invariant Feature Extraction) 역시 가우시안 스케일 공간 표현(Gaussian Scale-space Representation)에 광범위하게 의존한다. 스케일 불변 특징 변환(Scale-Invariant Feature Transform, SIFT)과 같은 알고리즘은 옥타브(Octave)라고 하는 서로 관련된 해상도 그룹(Group of Related Resolutions) 내부에서 여러 가우시안 평활화 이미지(Gaussian-smoothed Image)를 구성한다. 인접한 스케일 공간 이미지(Adjacent Scale-space Image) 사이의 차분을 조사하여 이미지 스케일의 변화에도 지속적으로 검출될 수 있는 특징적인 지역 구조(Distinctive Local Structure)를 식별한다.

스케일 공간 표현을 옥타브로 구성하는 방식은 해상도 수준마다 하나의 이미지만 포함하는 전통적인 가우시안 피라미드보다 더욱 세밀한 스케일 표본 추출(Finer Scale Sampling)을 제공한다. 각각의 다운샘플링 연산 이전에 여러 평활화 스케일(Multiple Smoothing Scale)을 평가할 수 있다. 이러한 접근 방식은 특징적 스케일 추정(Characteristic Scale Estimation)의 정밀도(Precision)를 향상시키지만, 더욱 단순한 해상도 계층 구조(Resolution Hierarchy)와 비교하여 계산 및 메모리 요구량(Computational and Memory Requirement)을 증가시킨다.

가우시안 피라미드의 실제 구현(Practical Implementation)에서는 이미지 경계(Image Boundary), 보간 방법(Interpolation Method), 평활화 커널(Smoothing Kernel), 표본 추출 정렬(Sampling Alignment)을 일관되게 처리해야 한다. 경계 확장(Boundary Extension)은 이미지 경계 근처의 필터링 응답(Filtering Response)에 영향을 미치는 반면, 일관되지 않은 좌표 매핑(Inconsistent Coordinate Mapping)은 수준 사이에서 공간적 정렬 오류(Spatial Misalignment)를 발생시킬 수 있다. OpenCV는 사전에 정의된 필터링 연산(Predefined Filtering Operation)을 사용하여 효율적인 피라미드 축소(Pyramid Reduction)와 확장(Pyramid Expansion)을 수행하기 위한 pyrDown 및 pyrUp과 같은 함수를 제공한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 가우시안 피라미드는 작은 표면 결함(Small Surface Defect), 중간 스케일의 질감 구조(Intermediate Texture Structure), 대규모 기하학적 이상(Large Geometric Abnormality)에 대한 동시 분석(Simultaneous Analysis)을 가능하게 한다. 이러한 계층적 표현(Hierarchical Representation)은 거친 수준에서 후보 영역(Candidate Region)을 식별하고 더욱 미세한 수준에서 상세 측정(Detailed Measurement)을 수행하는 검사 파이프라인(Inspection Pipeline)을 지원할 수 있다. 적절한 스케일 선택(Scale Selection)은 카메라 해상도(Camera Resolution), 물리적 픽셀 간격(Physical Pixel Spacing), 관련 결함의 예상 크기(Expected Defect Dimension)를 반영해야 한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 계층적 특징 추출(Hierarchical Feature Extraction), 스트라이드 합성곱(Strided Convolution), 풀링(Pooling), 다중 해상도 특징 맵(Multi-resolution Feature Map)을 통해 가우시안 피라미드와 밀접하게 관련된 개념을 통합한다. 특징 피라미드 네트워크(Feature Pyramid Network, FPN)는 여러 스케일에 걸친 객체 검출을 지원하기 위해 서로 다른 네트워크 깊이(Network Depth)의 정보를 추가적으로 결합한다. 고전적인 가우시안 피라미드와 달리 이러한 표현은 평활화된 이미지 강도(Smoothed Image Intensity)만을 포함하는 것이 아니라 학습된 의미론적 특징(Learned Semantic Feature)을 포함한다.

궁극적으로 가우시안 피라미드(Gaussian Pyramid)와 다중 스케일 분석(Multi-scale Analysis)은 점진적으로 서로 다른 공간 해상도에 걸쳐 시각적 정보(Visual Information)를 조사하기 위한 체계적인 프레임워크(Systematic Framework)를 확립한다. 가우시안 평활화(Gaussian Smoothing), 안티에일리어싱(Anti-aliasing), 계층적 다운샘플링(Hierarchical Downsampling), 스케일 의존적 특징 추출(Scale-dependent Feature Extraction), 거친 수준에서 미세한 수준으로의 처리(Coarse-to-fine Processing)의 결합은 고전적 컴퓨터 비전(Classical Computer Vision)과 현대 다중 스케일 딥러닝 아키텍처(Modern Multi-scale Deep Learning Architecture)를 위한 중요한 기반(Foundation)을 제공한다.

## 02.24 SIFT SURF ORB BRIEF and BRISK [w/Code]

![](images/image26.png){width="7.268055555555556in" height="7.268055555555556in"}

지역 특징 검출 및 기술(Local Feature Detection and Description)은 특징적인 이미지 구조(Distinctive Image Structure)를 식별하고 서로 다른 이미지 사이의 대응 관계(Correspondence)를 확립하기 위한 고전적 컴퓨터 비전(Classical Computer Vision)의 기본적인 기법(Fundamental Technique)이다. 스케일 불변 특징 변환(Scale-Invariant Feature Transform, SIFT), 고속 강건 특징(Speeded-Up Robust Features, SURF), 방향성 FAST 및 회전된 BRIEF(Oriented FAST and Rotated BRIEF, ORB), 이진 강건 독립 기본 특징(Binary Robust Independent Elementary Features, BRIEF), 이진 강건 불변 스케일 조정 가능 특징점(Binary Robust Invariant Scalable Keypoints, BRISK)은 수작업 지역 특징 추출(Handcrafted Local Feature Extraction)의 중요한 접근 방식을 대표한다.

지역 특징 추출(Local Feature Extraction)은 일반적으로 특징점 검출(Keypoint Detection)과 특징 기술(Feature Description)이라고 하는 두 가지 상호 보완적 연산(Complementary Operation)으로 구성된다. 특징점 검출은 코너(Corner), 블롭(Blob), 질감 영역(Textured Region)과 같은 특징적인 공간 위치(Distinctive Spatial Location)를 식별하는 반면, 특징 기술은 주변 이미지 정보(Surrounding Image Information)를 수치적 표현(Numerical Representation)으로 변환한다. 이러한 표현은 관측 시점(Viewpoint), 조명(Illumination), 회전(Rotation), 이미지 스케일(Image Scale)의 변화에도 대응하는 구조(Corresponding Structure)를 인식할 수 있도록 한다.

일반적으로 SIFT로 약칭되는 스케일 불변 특징 변환(Scale-Invariant Feature Transform)은 가우시안 스케일 공간 분석(Gaussian Scale-space Analysis)과 그래디언트 방향 측정(Gradient Orientation Measurement)을 통해 특징적인 지역 특징 기술자(Distinctive Local Feature Descriptor)를 구성한다. SIFT는 스케일과 회전의 상당한 변화에도 지속적으로 인식할 수 있는 이미지 구조를 식별하도록 설계되었다. SIFT는 이미지 매칭(Image Matching), 객체 인식(Object Recognition), 파노라마 이미지 구성(Panoramic Image Construction), 3차원 장면 복원(Three-dimensional Scene Reconstruction)을 위한 견고한 기반(Foundation)을 제공한다.

SIFT는 여러 옥타브(Octave)로 구성된 가우시안 스케일 공간 표현(Gaussian Scale-space Representation)을 구축하는 과정으로 시작된다. 각각의 옥타브 내부에서 입력 이미지(Input Image)는 서로 다른 표준편차(Standard Deviation)를 가진 가우시안 커널(Gaussian Kernel)을 사용하여 점진적으로 평활화(Progressive Smoothing)된다. 인접한 평활화 이미지(Adjacent Smoothed Image)를 서로 차감하여 가우시안 차분 표현(Difference of Gaussians Representation, DoG)을 생성하며, 이는 중간 공간 스케일(Intermediate Spatial Scale)과 연관된 구조를 강조하고 스케일 정규화된 가우시안 라플라시안(Scale-normalized Laplacian of Gaussian)을 근사화한다.

잠재적인 SIFT 특징점(Potential SIFT Keypoint)은 가우시안 차분 스케일 공간(Difference of Gaussians Scale Space) 내부에서 지역 극값(Local Extrema)을 탐색함으로써 식별된다. 각각의 후보 특징점(Candidate Keypoint)은 공간 좌표(Spatial Coordinate)와 인접한 스케일 수준(Adjacent Scale Level)에 걸쳐 주변 표본(Neighboring Sample)과 비교된다. 후속 위치 결정 절차(Localization Procedure)는 각각의 후보에 대한 추정 위치(Estimated Position)와 스케일을 정제하는 동시에 낮은 대비 응답(Low-contrast Response)과 경계 형태의 특성(Edge-like Characteristic)이 지배적인 불안정한 구조(Unstable Structure)를 제거한다.

방향 할당(Orientation Assignment)은 검출된 각각의 SIFT 특징점에 대해 일관된 기준 방향(Consistent Reference Direction)을 확립한다. 그래디언트 크기(Gradient Magnitude)와 방향(Orientation)은 특징점을 둘러싼 지역적 이웃 영역(Local Neighborhood) 내부에서 계산되며, 각각의 기여도(Contribution)는 방향 히스토그램(Orientation Histogram)에 누적된다. 지배적인 히스토그램 피크(Dominant Histogram Peak)는 하나 이상의 기준 방향(Reference Orientation)을 결정하며, 이를 통해 후속 기술자가 지역 이미지 구조(Local Image Structure)를 기준으로 구성될 수 있도록 한다.

표준 SIFT 기술자(Standard SIFT Descriptor)는 방향이 정렬된 이웃 영역(Orientation-aligned Neighborhood)을 4×4 배열의 공간 셀(Spatial Cell)로 분할한다. 각각의 셀은 그래디언트 방향에 대한 8개 구간 히스토그램(Eight-bin Histogram)을 포함하며, 이를 통해 128개의 수치적 구성 요소(Numerical Component)를 가진 기술자가 생성된다. 기술자 값(Descriptor Value)에 대한 정규화(Normalization)와 클리핑(Clipping)은 특정 조명 변화(Illumination Variation)에 대한 민감도(Sensitivity)를 감소시키고, 예외적으로 강한 그래디언트 응답(Gradient Response)이 전체 표현을 지배하는 것을 방지한다.

SIFT는 특징적이고 상대적으로 강건한 지역 기술자(Robust Local Descriptor)를 제공하지만, 계산 요구량(Computational Requirement)이 상당할 수 있다. 가우시안 스케일 공간 구성(Gaussian Scale-space Construction), 극값 검출(Extrema Detection), 방향 추정(Orientation Estimation), 그래디언트 히스토그램 누적(Gradient Histogram Accumulation)은 처리 오버헤드(Processing Overhead)를 발생시킨다. 이러한 특성은 유용한 매칭 능력(Matching Capability)을 유지하면서 실행 시간(Execution Time)과 메모리 요구량(Memory Requirement)을 감소시키는 대안적 알고리즘(Alternative Algorithm)의 개발을 촉진하였다.

일반적으로 SURF로 약칭되는 고속 강건 특징(Speeded-Up Robust Features)은 SIFT에 대한 계산적으로 효율적인 대안(Computationally Efficient Alternative)으로 도입되었다. SURF는 특징점 검출을 위해 근사 헤시안 행렬 응답(Approximate Hessian Matrix Response)을 사용하며, 특징 기술을 위해 하르 웨이블릿 응답(Haar Wavelet Response)을 사용한다. 이러한 설계는 이미지 회전(Image Rotation), 스케일 변화(Scale Variation), 중간 수준의 조명 변화(Moderate Illumination Change)에 대한 강건성(Robustness)을 유지하면서 효율적인 필터링(Efficient Filtering)과 스케일 공간 분석(Scale-space Analysis)을 강조한다.

SURF 검출기(SURF Detector)는 헤시안 행렬의 행렬식(Determinant of the Hessian Matrix)에 대한 근사값을 사용하여 지역 이미지 구조를 평가한다. 2차 가우시안 미분 응답(Second-order Gaussian Derivative Response)은 직사각형 박스 필터(Rectangular Box Filter)를 사용하여 근사화되며, 이러한 필터는 적분 이미지(Integral Image)를 통해 효율적으로 계산될 수 있다. 이러한 접근 방식은 필터 면적(Filter Area)에 비례하여 계산 비용(Evaluation Cost)을 증가시키지 않으면서 서로 다른 공간적 크기(Spatial Dimension)를 가진 필터를 적용할 수 있도록 한다.

SURF는 검출된 각각의 특징점을 둘러싼 이웃 영역 내부에서 수평 및 수직 하르 웨이블릿 응답(Horizontal and Vertical Haar Wavelet Response)을 분석함으로써 지배적 방향(Dominant Orientation)을 할당한다. 방향이 정렬된 영역(Orientation-aligned Region)은 이후 공간적 하위 영역(Spatial Subregion)으로 분할되며, 각각의 영역에서 웨이블릿 응답(Wavelet Response)과 해당 절댓값(Absolute Value)이 누적된다. 표준 SURF 기술자(Standard SURF Descriptor)는 64개의 수치적 구성 요소를 포함하며, 확장 구성(Extended Configuration)은 128차원 표현(128-dimensional Representation)을 생성한다.

SIFT와 비교하여 SURF는 근사 필터링(Approximate Filtering)과 적분 이미지 연산(Integral Image Operation)을 통해 계산 복잡도(Computational Complexity)를 감소시킨다. 그러나 매칭 성능(Matching Performance)은 이미지 특성(Image Characteristic), 구현 세부 사항(Implementation Detail), 기하학적 변환(Geometric Transformation)의 크기에 의존한다. SURF의 계산적 이점(Computational Advantage)은 현대 프로세서(Modern Processor), 최적화된 소프트웨어 라이브러리(Optimized Software Library), 하드웨어 가속 환경(Hardware Acceleration Environment)에 걸쳐 반드시 동일하게 나타나는 것은 아니다.

일반적으로 BRIEF로 약칭되는 이진 강건 독립 기본 특징(Binary Robust Independent Elementary Features)은 지역 특징 기술(Local Feature Description)에 대해 근본적으로 다른 접근 방식을 도입한다. BRIEF는 부동소수점 그래디언트 히스토그램(Floating-point Gradient Histogram)을 구성하는 대신 이진 강도 비교(Binary Intensity Comparison)를 통해 지역 이미지 패치(Local Image Patch)를 표현한다. 이러한 표현은 기술자 저장 공간 요구량(Descriptor Storage Requirement)을 상당히 감소시키며, 단순한 비트 단위 연산(Bitwise Operation)을 사용하여 효율적인 특징 매칭(Feature Matching)을 가능하게 한다.

BRIEF는 지역 이미지 패치 내부에서 선택된 위치 쌍(Selected Pair of Locations)의 강도값(Intensity Value)을 비교함으로써 이진 기술자(Binary Descriptor)를 구성한다. 각각의 비교 연산(Comparison Operation)은 어느 위치가 더욱 높은 강도값을 가지는지를 나타내는 이진값(Binary Value)을 생성한다. 사전에 정의된 표본 추출 패턴(Predefined Sampling Pattern)에 걸쳐 이러한 절차를 반복하면 압축된 이진 문자열(Compact Binary String)이 생성되며, 선택된 구성(Selected Configuration)에 따라 일반적으로 128비트, 256비트 또는 512비트를 포함한다.

센서 잡음(Sensor Noise)과 작은 지역적 강도 변동(Small Local Intensity Fluctuation)에 대한 민감도를 감소시키기 위해 BRIEF 강도 비교 이전에 이미지 평활화(Image Smoothing)가 일반적으로 적용된다. 비교 쌍(Comparison Pair)의 공간적 배열(Spatial Arrangement)은 기술자의 판별성(Descriptor Distinctiveness)과 안정성(Stability)에 영향을 미친다. 높은 상관관계(High Correlation)를 가진 위치 사이의 비교는 중복 정보(Redundant Information)를 생성할 수 있는 반면, 적절하게 분포된 표본 추출 쌍(Sampling Pair)은 결과적인 이진 표현(Binary Representation)의 판별 능력(Discriminative Capability)을 향상시킬 수 있다.

BRIEF는 완전한 특징점 검출 알고리즘(Complete Keypoint Detection Algorithm)이 아니라 주로 특징 기술자(Feature Descriptor)에 해당한다. 따라서 FAST 또는 다른 코너 검출 방법(Corner Detection Method)과 같은 별도의 검출기(Separate Detector)와 결합되어야 한다. 원래의 BRIEF 구성(Original BRIEF Formulation)은 상당한 이미지 회전이나 스케일 변화를 명시적으로 보상(Explicit Compensation)하지 않으므로 서로 대응하는 이미지 패치(Corresponding Image Patch)가 상당히 다른 이진 기술자를 생성할 수 있다.

일반적으로 ORB로 약칭되는 방향성 FAST 및 회전된 BRIEF(Oriented FAST and Rotated BRIEF)는 효율적인 특징점 검출(Efficient Keypoint Detection)과 회전 인식형 이진 특징 기술(Rotation-aware Binary Feature Description)을 결합한다. ORB는 특히 실시간 컴퓨터 비전 응용 분야(Real-time Computer Vision Application)에서 SIFT와 SURF에 대한 계산적으로 경량화된 대안(Computationally Lightweight Alternative)을 제공하도록 설계되었다. 이진 기술자와 효율적인 검출의 결합은 임베디드 시스템(Embedded System)과 자원 제약형 처리 환경(Resource-constrained Processing Environment)에 적합하도록 한다.

ORB 검출기(ORB Detector)는 일반적으로 FAST로 알려진 가속 세그먼트 검사 기반 특징(Features from Accelerated Segment Test)을 기반으로 한다. FAST는 중심 픽셀(Central Pixel)과 원형 표본 추출 패턴(Circular Sampling Pattern)을 따라 배열된 주변 픽셀(Surrounding Pixel) 사이의 강도 관계(Intensity Relationship)를 조사함으로써 후보 코너(Candidate Corner)를 식별한다. ORB는 여러 이미지 피라미드 수준(Image Pyramid Level)에 걸쳐 FAST 검출을 적용하며, 일반적으로 해리스 코너 응답(Harris Corner Response)을 사용하여 후보 특징점의 순위를 결정한다.

ORB는 지역 이미지 패치 내부의 공간 모멘트(Spatial Moment)를 계산하는 강도 중심점 방법(Intensity Centroid Method)을 통해 특징점 방향(Keypoint Orientation)을 추정한다. 패치 중심(Patch Center)에서 강도 중심점(Intensity Centroid)으로 향하는 방향은 기준 방향을 확립한다. 이후 BRIEF 표본 추출 패턴(BRIEF Sampling Pattern)은 추정된 방향(Estimated Orientation)에 따라 회전되며, 이를 통해 서로 대응하는 이미지 구조가 서로 다른 회전 구성(Rotational Configuration)에서 나타나는 경우 기술자의 강건성(Descriptor Robustness)을 향상시킨다.

ORB 기술자(ORB Descriptor)는 유용한 통계적 특성(Statistical Property)을 가진 이진 비교 검사(Binary Comparison Test)를 선택함으로써 전통적인 BRIEF를 추가적으로 개선한다. 상대적으로 높은 분산(High Variance)과 낮은 상관관계(Low Correlation)를 제공하는 검사가 선택되며, 이를 통해 이진 문자열에 의해 표현되는 판별적 정보(Discriminative Information)의 양이 증가한다. 표준 ORB 기술자(Standard ORB Descriptor)는 256비트를 포함하며, 특징점 하나당 단지 32바이트의 저장 공간(Storage Space)을 차지한다.

일반적으로 BRISK로 약칭되는 이진 강건 불변 스케일 조정 가능 특징점(Binary Robust Invariant Scalable Keypoints)은 효율적인 특징점 검출과 이진 특징 기술에 대한 또 다른 통합적 접근 방식(Integrated Approach)을 제공한다. BRISK는 스케일 공간 코너 검출(Scale-space Corner Detection)과 동심원(Concentric Circle)에 걸쳐 분포된 점들로 구성된 구조화된 표본 추출 패턴(Structured Sampling Pattern)을 결합한다. 이러한 설계는 이미지 스케일과 회전의 변화에 명시적으로 대응하면서 효율적인 매칭을 지원한다.

BRISK는 가속 세그먼트 검사 코너 검출기(Accelerated Segment Test Corner Detector)의 스케일 공간 구현(Scale-space Implementation)을 사용하여 특징점을 검출한다. 후보 응답(Candidate Response)은 이미지 위치(Image Position)와 인접한 스케일 수준에 걸쳐 평가되며, 이후 공간적 위치(Spatial Location)와 특징적 스케일(Characteristic Scale)에 대한 정제(Refinement)가 수행된다. 이러한 절차는 고정 스케일 코너 검출(Fixed-scale Corner Detection)에만 의존하지 않으면서 서로 다른 이미지 해상도(Image Resolution)에 걸쳐 대응하는 지역 구조를 식별할 수 있도록 한다.

BRISK 기술자(BRISK Descriptor)는 특징점 중심(Keypoint Center)으로부터 서로 다른 거리에 위치한 여러 표본 추출점(Sampling Point)을 포함하는 사전에 정의된 원형 표본 추출 패턴(Predefined Circular Sampling Pattern)을 사용한다. 지역 이미지 강도(Local Image Intensity)는 표본 추출 구성(Sampling Configuration)에 따라 평활화된다. 장거리 표본 추출 쌍(Long-distance Sampling Pair)은 방향 추정에 기여하는 반면, 단거리 표본 추출 쌍(Short-distance Sampling Pair)은 추정된 특징점 방향에 맞추어 정렬된 이후 이진 강도 비교를 생성한다.

표준 BRISK 기술자(Standard BRISK Descriptor)는 512비트를 포함하며, 이는 검출된 특징점 하나당 64바이트의 저장 공간에 해당한다. 구조화된 표본 추출 패턴은 ORB 및 BRIEF와 비교하여 기술자의 판별성(Descriptor Distinctiveness), 계산 효율성(Computational Efficiency), 기하학적 강건성(Geometric Robustness) 사이에서 서로 다른 균형(Balance)을 제공한다. 실제 매칭 성능(Actual Matching Performance)은 이미지 질감(Image Texture), 스케일 변화, 관측 조건(Viewing Condition), 검출기 구성(Detector Configuration)에 의존한다.

부동소수점 기술자(Floating-point Descriptor)와 이진 기술자(Binary Descriptor) 사이의 차이는 특징 매칭에 중요한 영향을 미친다. SIFT 및 SURF 기술자는 일반적으로 유클리드 거리(Euclidean Distance)를 사용하여 비교되는 반면, BRIEF, ORB, BRISK 기술자는 일반적으로 해밍 거리(Hamming Distance)를 사용하여 비교된다. 해밍 거리는 서로 다른 비트(Differing Bit)의 개수를 측정하며, 배타적 논리합(Exclusive OR, XOR)과 설정된 비트 수 계산(Population Count) 연산을 사용하여 효율적으로 계산될 수 있다.

특징 매칭(Feature Matching)은 유사한 수치적 표현을 가진 기술자를 식별함으로써 후보 대응 관계(Candidate Correspondence)를 확립한다. 최근접 이웃 매칭(Nearest-neighbor Matching), 상호 일관성 검사(Mutual Consistency Checking), 거리 비율 검사(Distance Ratio Test)는 모호한 대응 관계(Ambiguous Correspondence)를 감소시킬 수 있다. 그러나 반복적 질감(Repetitive Texture)과 시각적으로 유사한 구조(Visually Similar Structure)는 서로 관련되지 않은 이미지 위치 사이에서 잘못된 매칭(Incorrect Match)을 생성할 수 있으므로 기술자 유사도(Descriptor Similarity)만으로는 기하학적 일관성(Geometric Consistency)을 보장할 수 없다.

기하학적 검증(Geometric Verification)은 신뢰할 수 있는 특징 대응 관계(Reliable Feature Correspondence)를 식별하기 위한 추가적인 메커니즘(Additional Mechanism)을 제공한다. 일반적으로 RANSAC으로 약칭되는 무작위 표본 합의(Random Sample Consensus)는 일관되지 않은 매칭(Inconsistent Match)을 제거하면서 기하학적 변환 모델(Geometric Transformation Model)을 추정할 수 있다. 응용 분야에 따라 이러한 모델에는 서로 다른 카메라 관측(Camera Observation) 사이의 관계를 설명하는 아핀 변환(Affine Transformation), 호모그래피(Homography), 기본 행렬(Fundamental Matrix), 필수 행렬(Essential Matrix)이 포함될 수 있다.

OpenCV와 같은 파이썬 라이브러리(Python Library)는 이러한 지역 특징 추출 방법(Local Feature Extraction Method)에 대한 실용적인 구현(Practical Implementation)을 제공한다. SIFT, ORB, BRISK는 전용 특징 검출기 및 기술자 인터페이스(Dedicated Feature Detector and Descriptor Interface)를 통해 사용할 수 있는 반면, BRIEF와 SURF의 사용 가능 여부(Availability)는 추가 모듈(Additional Module)과 빌드 구성(Build Configuration)에 의존한다. 올바른 구현(Correct Implementation)을 위해서는 호환 가능한 기술자 데이터 유형(Compatible Descriptor Data Type), 거리 측정 지표(Distance Metric), 검출기 매개변수(Detector Parameter), 특징 매칭 절차(Feature Matching Procedure)가 필요하다.

산업용 컴퓨터 비전(Industrial Computer Vision)과 로보틱스(Robotics)에서 지역 특징 알고리즘(Local Feature Algorithm)은 이미지 정합(Image Registration), 부품 식별(Component Identification), 시각적 위치 추정(Visual Localization), 동시적 위치 추정 및 지도 작성(Simultaneous Localization and Mapping, SLAM), 움직임 추정(Motion Estimation)을 지원한다. 이진 기술자는 계산 자원이 제한된 플랫폼(Computationally Constrained Platform)에 특히 매력적인 선택지인 반면, 부동소수점 기술자는 까다로운 시각적 조건(Challenging Visual Condition)에서 더욱 높은 특징 판별성(Feature Distinctiveness)을 요구하는 응용 분야에 이점을 제공할 수 있다.

현대 딥러닝 아키텍처(Modern Deep Learning Architecture)는 학습 기반 지역 특징 검출기 및 기술자(Learned Local Feature Detector and Descriptor)를 점차 광범위하게 사용하고 있지만, 고전적 방법(Classical Method)은 계산적 기준 모델(Computational Baseline)과 상호 보완적 시각 표현(Complementary Visual Representation)으로서 여전히 중요한 가치를 가진다. 하이브리드 시스템(Hybrid System)은 수작업 특징점(Handcrafted Keypoint)을 학습된 특징 임베딩(Learned Feature Embedding), 기하학적 검증(Geometric Verification), 신경망 기반 대응 관계 추정(Neural Correspondence Estimation)과 결합할 수 있다. 따라서 SIFT, SURF, ORB, BRIEF, BRISK에 대한 이해는 고전적 컴퓨터 비전 시스템(Classical Computer Vision System)과 현대 컴퓨터 비전 시스템(Modern Computer Vision System)을 위한 중요한 기반(Foundation)을 제공한다.

## 02.25 DAISY and Dense Descriptors

![](images/image27.png){width="7.268055555555556in" height="7.268055555555556in"}

데이지(DAISY)와 밀집 기술자(Dense Descriptor)는 규칙적으로 분포된 공간적 위치(Regularly Distributed Spatial Location)에 걸쳐 지역 이미지 구조(Local Image Structure)를 특성화하도록 설계된 수작업 시각 특징(Handcrafted Visual Feature)의 중요한 범주를 나타낸다. 특징적인 지점에서만 기술자를 추출하는 전통적인 특징점 기반 방법(Conventional Keypoint-based Method)과 달리, 밀집 기술자 접근 방식(Dense Descriptor Approach)은 이미지 영역(Image Region)에 대한 체계적인 공간적 포괄성(Systematic Spatial Coverage)을 제공한다. 이러한 특성은 밀집 대응 관계 추정(Dense Correspondence Estimation), 이미지 정합(Image Registration), 질감 인식(Texture Recognition), 장면 분석(Scene Analysis)에 특히 유용하다.

SIFT, SURF, ORB, BRISK를 포함하는 전통적인 지역 특징 추출 방법(Traditional Local Feature Extraction Method)은 유용한 정보를 포함하는 이미지 위치(Informative Image Location)를 식별하기 위해 특징점 검출기(Keypoint Detector)에 의존하는 경우가 많다. 이러한 전략은 계산 요구량(Computational Requirement)을 감소시키지만, 약한 그래디언트(Weak Gradient) 또는 제한적인 특징적 구조(Limited Distinctive Structure)를 포함하는 영역에서는 불충분한 공간적 포괄성(Insufficient Spatial Coverage)을 제공할 수 있다. 밀집 특징 추출(Dense Feature Extraction)은 전통적인 특징점 검출과 독립적으로 사전에 결정된 공간 위치(Predetermined Spatial Position)에서 기술자를 계산함으로써 이러한 한계를 해결한다.

밀집 기술자는 일반적으로 전체 이미지(Entire Image) 또는 선택된 관심 영역(Selected Region of Interest, ROI)을 포괄하는 규칙적인 간격의 표본 추출 격자(Regularly Spaced Sampling Grid)에서 추출된다. 인접한 표본 추출 위치(Neighboring Sampling Location) 사이의 간격(Spacing)은 결과적인 표현의 밀도(Density)를 결정한다. 작은 표본 추출 간격(Smaller Sampling Interval)은 더욱 높은 공간적 포괄성과 상세한 대응 관계 정보(Detailed Correspondence Information)를 제공하는 반면, 큰 간격(Larger Interval)은 계산 요구량과 기술자 저장 비용(Descriptor Storage Cost)을 감소시킨다.

데이지 기술자(DAISY Descriptor)는 밀집 특징 추출과 광기선 이미지 매칭(Wide-baseline Image Matching)에 특히 적합한 효율적인 지역 이미지 표현(Efficient Local Image Representation)으로 개발되었다. 이러한 설계는 공간적으로 분포된 히스토그램(Spatially Distributed Histogram)을 통해 그래디언트 방향 정보(Gradient Orientation Information)를 통합하며, SIFT와 여러 개념적 유사성(Conceptual Similarity)을 공유한다. 그러나 DAISY는 다수의 인접한 이미지 위치에서 특징이 추출될 때 중복 연산(Redundant Operation)을 감소시키도록 기술자 계산(Descriptor Computation)을 재구성한다.

DAISY의 수학적 기반(Mathematical Foundation)은 수평 및 수직 이미지 그래디언트(Horizontal and Vertical Image Gradient)를 계산하는 과정으로 시작된다. 이러한 그래디언트는 지역적 강도 변화(Local Intensity Variation)를 설명하며, 경계 강도(Edge Strength)와 구조적 방향(Structural Orientation)에 대한 정보를 제공한다. 이후 그래디언트 크기(Gradient Magnitude)와 방향(Orientation)은 전체 공간 영역(Spatial Domain)에 걸쳐 방향성 이미지 정보(Directional Image Information)를 특성화하는 방향별 응답 맵(Orientation-specific Response Map)을 구성하는 데 사용된다.

각각의 방향 응답 맵(Orientation Response Map)은 특정 방향 구간(Directional Interval)과 연관된 이미지 그래디언트의 기여도(Contribution)를 나타낸다. 사전에 정의된 방향(Predefined Orientation Direction)에 대한 그래디언트의 양의 투영(Positive Projection)을 사용하여 이러한 맵을 구성할 수 있다. 이러한 구성 방식(Organization)은 공간적 집계(Spatial Aggregation) 이전에 방향성 정보(Directional Information)가 독립적으로 처리될 수 있도록 하며, 지역 그래디언트 방향 히스토그램(Local Gradient Orientation Histogram)을 구성하기 위한 효율적인 기반(Foundation)을 확립한다.

가우시안 합성곱(Gaussian Convolution)은 여러 평활화 스케일(Smoothing Scale)에서 방향 응답 맵에 적용된다. 각각의 평활화된 맵(Smoothed Map)은 가우시안 표준편차(Gaussian Standard Deviation)에 의해 결정되는 공간적 이웃 영역(Spatial Neighborhood)에 걸쳐 방향성 그래디언트 정보(Directional Gradient Information)를 집계한다. 이러한 맵은 전체 이미지에 대해 계산되므로 다수의 공간적 위치에서 기술자를 구성할 때 해당 응답(Response)을 재사용(Reuse)할 수 있으며, 이를 통해 반복적인 이웃 영역 계산(Repeated Neighborhood Computation)을 방지한다.

DAISY의 공간 표본 추출 구조(Spatial Sampling Structure)는 규칙적으로 분포된 표본 추출점(Sampling Point)을 포함하는 여러 동심원 고리(Concentric Ring)로 둘러싸인 중심 위치(Central Location)로 구성된다. 이러한 배열은 데이지 꽃(Daisy Flower)의 기하학적 구성(Geometric Organization)과 유사하며, 이는 해당 기술자 명칭의 기원(Origin)을 제공한다. 각각의 표본 추출 위치는 주변 이미지 영역(Surrounding Image Region)의 방향성 특성(Directional Characteristic)을 설명하는 방향 히스토그램(Orientation Histogram)에 기여한다.

각각의 표본 추출 고리(Sampling Ring)와 연관된 가우시안 평활화 스케일(Gaussian Smoothing Scale)은 일반적으로 기술자 중심(Descriptor Center)으로부터의 거리가 증가함에 따라 증가한다. 내부 표본 추출 위치(Inner Sampling Location)는 상대적으로 지역화된 구조적 정보(Localized Structural Information)를 유지하는 반면, 외부 위치(Outer Location)는 더욱 넓은 공간적 이웃 영역(Broader Spatial Neighborhood)에 걸쳐 정보를 집계한다. 이러한 배열은 DAISY가 단일 특징 표현(Single Feature Representation) 내부에서 미세한 지역적 세부 정보(Fine Local Detail)와 점진적으로 더욱 거친 문맥적 정보(Coarse Contextual Information)를 결합할 수 있도록 한다.

DAISY 기술자의 차원 수(Dimensionality)는 동심원 고리의 개수(Number of Concentric Rings), 고리당 표본 추출 위치(Sampling Locations per Ring), 방향 채널(Orientation Channel)의 개수에 의존한다. 세 개의 고리, 고리당 여덟 개의 표본 추출 위치, 여덟 개의 방향 채널을 포함하는 구성(Configuration)은 중심 위치를 포함하여 총 25개의 공간적 히스토그램 위치(Spatial Histogram Location)를 생성한다. 이러한 히스토그램을 연결(Concatenation)하면 200개의 수치적 구성 요소(Numerical Component)를 포함하는 기술자가 생성된다.

기술자 정규화(Descriptor Normalization)는 이미지 대비(Image Contrast)와 조명(Illumination)의 변화에 대한 민감도(Sensitivity)를 감소시키는 데 중요한 역할을 한다. 개별 방향 히스토그램(Individual Orientation Histogram) 또는 전체 기술자(Complete Descriptor)는 해당 수치적 크기(Numerical Magnitude)에 따라 정규화될 수 있다. 적절한 정규화(Appropriate Normalization)는 균일한 대비 스케일링(Uniform Contrast Scaling)의 영향을 감소시키면서 상대적인 방향성 정보(Relative Directional Information)를 보존하지만, 모든 형태의 광도 변화(Photometric Variation)를 제거할 수 있는 것은 아니다.

전통적인 SIFT 기술자 구성(Conventional SIFT Descriptor Construction)과 비교하여 DAISY는 밀집하게 분포된 이미지 위치(Densely Distributed Image Location)에서 특징을 평가해야 하는 경우 상당한 계산적 이점(Computational Advantage)을 제공한다. SIFT는 전통적으로 개별 지역 패치(Individual Local Patch) 내부에서 그래디언트 히스토그램(Gradient Histogram)을 누적하는 반면, DAISY는 전역적으로 계산된 방향 응답 맵(Globally Computed Orientation Response Map)과 해당 가우시안 평활화 버전(Gaussian-smoothed Version)을 재사용한다. 이러한 구성 방식은 중첩되는 기술자 이웃 영역(Overlapping Descriptor Neighborhood)에 걸친 중복 처리(Redundant Processing)를 감소시킨다.

DAISY 기술자는 일반적으로 부동소수점 특징 벡터(Floating-point Feature Vector)로 표현되며, 유클리드 거리(Euclidean Distance) 또는 기타 적절한 유사도 측정값(Similarity Measurement)을 사용하여 비교된다. 서로 대응하는 이미지 위치(Corresponding Image Location)는 유사한 지역 그래디언트 방향 분포(Local Gradient Orientation Distribution)를 생성할 것으로 예상된다. 그럼에도 불구하고 반복적 질감(Repetitive Texture), 약한 질감의 표면(Weakly Textured Surface), 상당한 기하학적 및 광도 변환(Geometric and Photometric Transformation)이 발생하는 영역에서는 기술자 유사도(Descriptor Similarity)가 모호해질 수 있다.

밀집 대응 관계 추정(Dense Correspondence Estimation)은 제한된 수의 특징적인 특징점(Distinctive Keypoint)만을 매칭하는 대신 두 개 이상의 이미지 내부에 존재하는 다수의 공간적 위치 사이의 관계를 확립한다. DAISY는 광범위한 이미지 영역(Extensive Image Region)에 걸쳐 기술자를 효율적으로 평가할 수 있기 때문에 이러한 상황에서 특히 유용하다. 이러한 대응 관계 정보(Correspondence Information)는 스테레오 비전(Stereo Vision), 깊이 추정(Depth Estimation), 3차원 복원(Three-dimensional Reconstruction), 기하학적 이미지 정렬(Geometric Image Alignment)을 지원한다.

광기선 스테레오 비전(Wide-baseline Stereo Vision)은 카메라 관측 시점(Camera Viewpoint)의 차이로 인해 서로 대응하는 구조가 상당한 외형 변화(Appearance Change)를 나타낼 수 있으므로 중요한 기술적 과제(Technical Challenge)를 제시한다. DAISY는 이러한 조건에서 대응 관계 추정을 지원할 수 있는 상대적으로 강건한 지역 구조 표현(Robust Local Structural Representation)을 제공한다. 그러나 성공적인 매칭(Successful Matching)은 기하학적 제약 조건(Geometric Constraint), 가려짐 처리(Occlusion Handling), 기술자 구성(Descriptor Configuration), 관측된 장면(Observed Scene)의 특성에도 의존한다.

밀집 기술자 매칭(Dense Descriptor Matching)은 모호한 지역 대응 관계(Ambiguous Local Correspondence)를 해결하기 위해 추가적인 공간적 일관성 제약 조건(Spatial Consistency Constraint)을 필요로 하는 경우가 많다. 인접한 이미지 위치는 특히 동일한 물리적 표면(Physical Surface)에 속하는 경우 서로 관련된 변위 패턴(Related Displacement Pattern)을 나타내는 경우가 많다. 기술자 유사도를 기하학적 또는 공간적 정규화 제약(Geometric or Spatial Regularization)과 결합하면 객체 경계(Object Boundary)와 깊이 변화(Depth Change)에 연관된 의미 있는 불연속성(Meaningful Discontinuity)을 보존하면서 대응 관계의 신뢰성(Correspondence Reliability)을 향상시킬 수 있다.

기술자 반경(Descriptor Radius)의 선택은 DAISY에 의해 표현되는 이미지 이웃 영역(Image Neighborhood)의 공간적 범위(Spatial Extent)를 결정한다. 작은 반경(Smaller Radius)은 미세한 지역 구조(Fine Local Structure)를 강조하고 공간적 지역화(Spatial Localization)를 향상시키는 반면, 큰 반경(Larger Radius)은 판별성(Distinctiveness)을 증가시킬 수 있는 더욱 넓은 문맥적 정보(Broader Contextual Information)를 통합한다. 그러나 과도하게 큰 이웃 영역(Excessively Large Neighborhood)은 서로 관련되지 않은 구조를 결합하거나 객체 경계를 가로지를 수 있으며, 이에 따라 대응 관계 정확도(Correspondence Accuracy)를 감소시킬 수 있다.

인접한 기술자는 중첩된 이미지 정보(Overlapping Image Information)를 포함하는 경우가 많으므로 표본 추출 밀도(Sampling Density)와 기술자 반경을 함께 고려해야 한다. 매우 높은 밀도의 표본 추출(Dense Sampling)과 큰 기술자 이웃 영역(Large Descriptor Neighborhood)을 결합하면 높은 상관관계(High Correlation)를 가진 특징 벡터와 상당한 메모리 소비량(Memory Consumption)이 발생할 수 있다. 따라서 적절한 매개변수 선택(Parameter Selection)은 공간적 포괄성, 구조적 판별성(Structural Distinctiveness), 계산 효율성(Computational Efficiency), 후속 응용 분야(Downstream Application)의 요구 사항 사이에서 균형을 확보해야 한다.

명시적으로 방향 정규화(Orientation Normalization) 및 스케일 적응(Scale Adaptation)이 적용된 특징점 기술자(Keypoint Descriptor)와 달리, 표준 밀집 DAISY 표현(Standard Dense DAISY Representation)은 회전 불변성(Rotation Invariance)이나 스케일 불변성(Scale Invariance)을 자동으로 보장하지 않는다. 원형 표본 추출 배열(Circular Sampling Arrangement)은 방향 정렬(Orientation Alignment)을 통합하기 위한 편리한 구조를 제공하며, 다중 스케일 추출(Multi-scale Extraction)은 크기 변화(Size Variation)에 대한 강건성(Robustness)을 향상시킬 수 있다. 이러한 추가 연산(Additional Operation)은 예상되는 기하학적 변환(Expected Geometric Transformation)에 따라 구성되어야 한다.

다중 스케일 밀집 기술자 추출(Multi-scale Dense Descriptor Extraction)은 여러 이미지 해상도(Image Resolution) 또는 이웃 영역 크기(Neighborhood Size)에서 특징 표현(Feature Representation)을 구성함으로써 전통적인 밀집 표본 추출(Conventional Dense Sampling)을 확장한다. 가우시안 피라미드(Gaussian Pyramid)는 이러한 표현을 구성하기 위한 효율적인 메커니즘(Efficient Mechanism)을 제공한다. 여러 스케일에 걸쳐 기술자를 결합하면 컴퓨터 비전 시스템(Computer Vision System)이 단일 해상도에서는 충분히 표현되지 않을 수 있는 미세한 질감 세부 정보(Fine Texture Detail)와 더욱 넓은 구조적 패턴(Broader Structural Pattern)을 모두 특성화할 수 있다.

밀집 SIFT(Dense SIFT)는 밀집 수작업 특징 추출(Dense Handcrafted Feature Extraction)의 또 다른 중요한 사례를 제공한다. 밀집 SIFT는 SIFT 기술자를 검출된 스케일 공간 극값(Detected Scale-space Extrema)으로 제한하는 대신 규칙적으로 분포된 이미지 위치에서 그래디언트 기반 기술자(Gradient-based Descriptor)를 평가한다. 밀집 SIFT와 DAISY는 모두 지역 그래디언트 방향 분포를 특성화하지만, 공간 표본 추출 배열(Spatial Sampling Arrangement), 집계 메커니즘(Aggregation Mechanism), 계산 구성(Computational Organization)은 서로 다르다.

밀집 특징 표현(Dense Feature Representation)은 지역 이진 패턴(Local Binary Patterns, LBP), 가보르 필터(Gabor Filter), 방향성 그래디언트 히스토그램(Histogram of Oriented Gradients, HOG), 지역 통계적 측정값(Local Statistical Measurement)을 사용하여 구성될 수도 있다. 각각의 기술자 계열(Descriptor Family)은 강도 관계(Intensity Relationship), 방향성 질감(Directional Texture), 경계 분포(Edge Distribution), 통계적 변화(Statistical Variation)를 포함하는 서로 다른 시각적 특성(Visual Characteristic)을 강조한다. 상호 보완적인 밀집 기술자(Complementary Dense Descriptor)를 결합하면 개별 특징이 불충분한 정보를 제공하는 경우 복잡한 이미지 영역(Complex Image Region)의 표현을 향상시킬 수 있다.

이미지 분류(Image Classification)와 질감 인식(Texture Recognition)에서 밀집 기술자는 고정 차원 이미지 표현(Fixed-dimensional Image Representation)으로 집계되는 경우가 많다. 시각 단어 집합(Bag of Visual Words, BoVW), 지역적으로 집계된 기술자 벡터(Vector of Locally Aggregated Descriptors, VLAD), 피셔 벡터(Fisher Vector)와 같은 방법은 이미지 전체에 걸친 지역 특징의 분포(Distribution of Local Features)를 요약한다. 이러한 접근 방식은 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)이 서로 다른 개수의 표본 추출 기술자(Sampled Descriptor)를 포함하는 이미지를 처리할 수 있도록 한다.

밀집 기술자 맵(Dense Descriptor Map)은 공간적 높이(Spatial Height), 공간적 너비(Spatial Width), 기술자 채널(Descriptor Channel)을 포함하는 다차원 텐서(Multidimensional Tensor)로 표현될 수 있다. 각각의 공간적 위치는 주변 이미지 이웃 영역을 특성화하는 특징 벡터(Feature Vector)에 대응한다. 이러한 구성은 합성곱 신경망 특징 맵(Convolutional Neural Network Feature Map)과의 개념적 관계(Conceptual Relationship)를 확립하며, 합성곱 신경망 특징 맵 역시 공간적으로 분포된 이미지 위치와 다차원 특징 표현(Multidimensional Feature Representation)을 연관시킨다.

DAISY의 실제 구현(Practical Implementation)은 scikit-image와 같은 파이썬 라이브러리(Python Library) 및 OpenCV의 추가 특징 모듈(Additional Feature Module)을 통해 사용할 수 있다. 구성 가능한 매개변수(Configurable Parameter)에는 일반적으로 기술자 반경, 표본 추출 간격(Sampling Step), 고리 개수(Number of Rings), 고리당 히스토그램(Histograms per Ring), 방향 채널, 정규화 방법(Normalization Method)이 포함된다. 서로 다른 이미지에서 추출된 기술자를 비교하거나 재현 가능한 컴퓨터 비전 파이프라인(Reproducible Computer Vision Pipeline)을 구성할 때는 일관된 매개변수 설정(Consistent Parameter Setting)이 필수적이다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 밀집 기술자는 표면 검사(Surface Inspection), 재료 특성화(Material Characterization), 이미지 정렬(Image Alignment), 지역화된 구조적 이상(Localized Structural Abnormality)의 식별을 지원할 수 있다. 이러한 기술자의 체계적인 공간적 포괄성은 결함(Defect)이 전통적인 특징점에 대응하지 않는 경우 특히 가치가 있다. 현대 하이브리드 아키텍처(Modern Hybrid Architecture)는 밀집 수작업 기술자(Dense Handcrafted Descriptor)를 학습된 신경망 특징(Learned Neural Feature)과 추가적으로 결합할 수 있으며, 이를 통해 인식(Recognition), 대응 관계 추정(Correspondence Estimation), 다중 스케일 시각 분석(Multi-scale Visual Analysis)을 위한 상호 보완적인 구조적 정보(Complementary Structural Information)를 제공한다.

## 02.26 Dense SIFT and Classical Embeddings

![](images/image28.png){width="7.268055555555556in" height="7.268055555555556in"}

밀집 SIFT(Dense SIFT)와 고전적 임베딩(Classical Embedding)은 지역 이미지 구조(Local Image Structure)를 컴퓨터 비전(Computer Vision)과 기계학습(Machine Learning)에 적합한 수치적 표현(Numerical Representation)으로 변환하는 중요한 접근 방식을 나타낸다. 밀집 SIFT는 체계적으로 분포된 공간적 위치(Systematically Distributed Spatial Location)에서 기술자(Descriptor)를 추출함으로써 전통적인 스케일 불변 특징 변환(Scale-Invariant Feature Transform, SIFT)을 확장한다. 이후 고전적 임베딩 방법은 이러한 지역 기술자 집합(Local Descriptor Collection)을 인식(Recognition), 분류(Classification), 검색(Retrieval), 유사도 분석(Similarity Analysis)을 지원하는 구조화된 표현(Structured Representation)으로 변환한다.

전통적인 SIFT(Conventional SIFT)는 지역 그래디언트 기반 기술자(Local Gradient-based Descriptor)를 구성하기 이전에 가우시안 스케일 공간 분석(Gaussian Scale-space Analysis)을 통해 특징적인 특징점(Distinctive Keypoint)을 식별한다. 이러한 접근 방식은 이미지 매칭(Image Matching)을 위한 신뢰할 수 있는 특징(Reliable Feature)을 제공하지만, 검출된 특징점의 개수(Number of Keypoints)와 공간적 분포(Spatial Distribution)는 이미지마다 상당히 달라진다. 밀집 SIFT는 사전에 정의된 표본 추출 위치(Predefined Sampling Location)에서 기술자를 추출함으로써 이러한 한계를 해결하며, 이를 통해 더욱 일관된 시각 정보 포괄성(Consistent Visual Information Coverage)을 제공한다.

밀집 SIFT는 일반적으로 이미지 또는 선택된 관심 영역(Selected Region of Interest, ROI) 전체에 걸쳐 규칙적인 간격의 2차원 표본 추출 격자(Regularly Spaced Two-dimensional Sampling Grid)를 사용한다. 각각의 표본 추출 위치(Sampling Location)는 그래디언트 정보(Gradient Information)가 추출되는 지역적 이웃 영역(Local Neighborhood)의 중심을 정의한다. 인접한 표본 추출 위치 사이의 거리(Distance)는 표본 추출 밀도(Sampling Density)를 결정하며, 공간적 포괄성(Spatial Coverage), 계산 복잡도(Computational Complexity), 생성되는 특징 기술자의 총개수(Total Number of Feature Descriptors)에 영향을 미친다.

기본적인 기술자 구성 과정(Fundamental Descriptor Construction Process)은 전통적인 SIFT와 밀접하게 관련된다. 수평 및 수직 이미지 그래디언트(Horizontal and Vertical Image Gradient)는 지역 그래디언트 크기(Local Gradient Magnitude)와 방향(Orientation)을 결정하기 위해 계산된다. 각각의 지역적 이웃 영역은 공간 셀(Spatial Cell)로 분할되며, 그래디언트 기여도(Gradient Contribution)는 방향 히스토그램(Orientation Histogram)에 누적된다. 이후 이러한 히스토그램은 주변 이미지 구조(Surrounding Image Structure)에 대한 수치적 표현을 생성하기 위해 연결(Concatenation)된다.

표준 밀집 SIFT 기술자(Standard Dense SIFT Descriptor)는 일반적으로 4×4 배열의 공간 셀을 포함하며, 각각의 셀은 8개의 그래디언트 방향 구간(Gradient Orientation Bin)을 표현한다. 이러한 구성(Configuration)은 지역 방향성 정보(Local Directional Information)의 분포를 설명하는 128차원 특징 벡터(128-dimensional Feature Vector)를 생성한다. 기술자 정규화(Descriptor Normalization)와 클리핑(Clipping)은 대비 변화(Contrast Variation)에 대한 민감도(Sensitivity)를 감소시키고, 비정상적으로 강한 그래디언트 응답(Gradient Response)이 전체 표현을 지배하는 것을 방지한다.

전통적인 SIFT와 달리 밀집 SIFT는 각각의 표본 추출 위치에 대해 지배적 방향(Dominant Orientation)이나 특징적 스케일(Characteristic Scale)을 반드시 독립적으로 추정하지는 않는다. 많은 구현 방식(Implementation)은 일관된 특징 구성(Consistent Feature Organization)을 유지하기 위해 고정된 기술자 방향(Fixed Descriptor Orientation)과 사전에 정의된 공간 스케일(Predefined Spatial Scale)을 사용한다. 따라서 회전 불변성(Rotation Invariance)과 스케일 불변성(Scale Invariance)이 자동으로 보장되지는 않지만, 추가적인 방향 정렬(Orientation Alignment)과 다중 스케일 추출(Multi-scale Extraction)을 통해 기하학적 강건성(Geometric Robustness)을 향상시킬 수 있다.

다중 스케일 밀집 SIFT(Multi-scale Dense SIFT)는 여러 해상도(Resolution)에서 이미지를 분석하거나 다양한 기술자 이웃 영역 크기(Descriptor Neighborhood Size)를 사용함으로써 고정 스케일 기술자 추출(Fixed-scale Descriptor Extraction)을 확장한다. 가우시안 피라미드(Gaussian Pyramid)는 이러한 표현을 구성하기 위한 효율적인 메커니즘(Efficient Mechanism)을 제공한다. 작은 이웃 영역(Smaller Neighborhood)은 미세한 경계(Fine Edge)와 지역화된 질감(Localized Texture)을 강조하는 반면, 큰 이웃 영역(Larger Neighborhood)은 원본 이미지 내부의 더욱 넓은 구조적 패턴(Broader Structural Pattern)과 문맥적 관계(Contextual Relationship)를 포착한다.

표본 추출 간격(Sampling Interval)과 기술자 이웃 영역 크기는 밀집 SIFT의 성능(Performance)에 상당한 영향을 미친다. 밀접하게 배치된 표본 추출 위치(Closely Spaced Sampling Location)는 상세한 공간적 포괄성을 제공하지만, 중첩되는 이웃 영역(Overlapping Neighborhood) 사이에서 상당한 중복성(Redundancy)을 발생시킨다. 더욱 큰 표본 추출 간격은 계산 및 메모리 요구량(Computational and Memory Requirement)을 감소시키지만, 작은 시각적 구조(Small Visual Structure)를 놓칠 수 있다. 따라서 적절한 매개변수 선택(Parameter Selection)은 이미지 해상도(Image Resolution), 객체 크기(Object Dimension), 응용 분야별 정확도 요구 사항(Application-specific Accuracy Requirement)에 의존한다.

밀집 SIFT는 일반적으로 이미지 크기(Image Dimension), 표본 추출 밀도, 선택된 추출 스케일(Selected Extraction Scale)에 따라 개수가 달라지는 지역 특징 벡터 집합(Local Feature Vector Collection)을 생성한다. 이러한 집합은 유용한 구조적 정보(Structural Information)를 포함하지만, 가변적인 크기(Variable Size)로 인해 전통적인 기계학습 알고리즘(Conventional Machine Learning Algorithm)과 직접 통합하기 어렵다. 고전적 임베딩 기법(Classical Embedding Technique)은 지역 기술자 집합을 일관된 수치적 표현(Consistent Numerical Representation)으로 변환함으로써 이러한 문제를 해결한다.

임베딩(Embedding)은 객체(Object), 관측값(Observation) 또는 특징 집합(Feature Collection)을 벡터 공간(Vector Space)으로 매핑(Mapping)하는 수치적 표현이다. 고전적 컴퓨터 비전(Classical Computer Vision)에서 임베딩은 일반적으로 통계적 변환(Statistical Transformation), 차원 축소(Dimensionality Reduction), 특징 인코딩(Feature Encoding), 집계(Aggregation)를 통해 구성된다. 이러한 방법의 목적은 의미 있는 시각적 관계(Meaningful Visual Relationship)를 보존하면서 거리 측정(Distance Measurement), 분류(Classification), 군집화(Clustering), 검색(Retrieval)에 적합한 표현을 생성하는 것이다.

일반적으로 PCA로 약칭되는 주성분 분석(Principal Component Analysis)은 밀집 SIFT 기술자를 저차원 특징 공간(Lower-dimensional Feature Space)으로 변환하기 위해 널리 사용되는 방법을 제공한다. PCA는 학습 기술자 집합(Training Descriptor Collection)에서 가장 큰 분산(Greatest Variance)과 연관된 직교 방향(Orthogonal Direction)을 식별한다. 선택된 주성분(Selected Principal Component)에 기술자를 투영(Projection)하면 원래의 통계적 변동(Original Statistical Variation) 중 상당 부분을 유지하면서 차원 수(Dimensionality)를 감소시킬 수 있다.

PCA 기반 차원 축소(PCA-based Dimensionality Reduction)는 기술자 저장 공간 요구량(Descriptor Storage Requirement)을 감소시키고 후속 특징 인코딩(Subsequent Feature Encoding)과 매칭(Matching) 과정에서 계산 효율성(Computational Efficiency)을 향상시킬 수 있다. 예를 들어 128차원 밀집 SIFT 기술자는 64차원 또는 32차원 표현으로 투영될 수 있다. 그러나 높은 분산을 가진 방향(High-variance Direction)을 유지한다고 해서 특정 인식 작업(Recognition Task)과 관련된 모든 특징 구성 요소(Feature Component)가 반드시 보존되는 것은 아니다.

백색화(Whitening)는 특징 구성 요소 사이의 상관관계(Correlation)를 감소시키고 각각의 분산(Variance)을 근사적으로 균등화(Equalization)하는 추가적인 통계적 변환(Additional Statistical Transformation)을 제공한다. PCA와 결합되는 경우 백색화는 해당 고유값(Eigenvalue)에 따라 투영된 구성 요소(Projected Component)의 크기를 재조정(Rescaling)한다. 이러한 변환은 특정 거리 기반 비교(Distance-based Comparison)를 향상시킬 수 있지만, 낮은 분산을 가진 구성 요소(Low-variance Component)를 과도하게 증폭(Excessive Amplification)하면 잡음 민감도(Noise Sensitivity)와 수치적 불안정성(Numerical Instability)이 증가할 수 있다.

일반적으로 ICA로 약칭되는 독립 성분 분석(Independent Component Analysis)은 고전적 특징 변환(Classical Feature Transformation)에 대한 또 다른 접근 방식을 제공한다. 주로 최대 분산(Maximum Variance)을 가지는 비상관 방향(Uncorrelated Direction)을 식별하는 PCA와 달리, ICA는 적절한 모델링 가정(Modeling Assumption)하에서 통계적으로 독립적인 구성 요소(Statistically Independent Component)를 복원하고자 한다. 이러한 변환은 수작업 기술자(Handcrafted Descriptor) 내부의 대안적인 구조적 패턴(Alternative Structural Pattern)을 발견하고 후속 시각 인식 작업(Visual Recognition Task)을 위한 상호 보완적 표현(Complementary Representation)을 제공할 수 있다.

시각 단어 집합 모델(Bag of Visual Words Model, BoVW)은 밀집 SIFT 기술자를 집계하기 위한 가장 영향력 있는 고전적 임베딩 접근 방식 중 하나를 나타낸다. 이러한 방법은 학습 이미지 집합(Training Image Collection)에서 추출된 지역 기술자를 군집화함으로써 시각 어휘(Visual Vocabulary)를 구성한다. 각각의 군집 중심(Cluster Center)은 특정 경계 구성(Edge Configuration)이나 질감 특성(Texture Characteristic)과 같이 반복적으로 나타나는 지역 구조적 패턴(Recurring Local Structural Pattern)에 대응하는 시각 단어(Visual Word)를 표현한다.

K-평균 군집화(K-means Clustering)는 시각 단어 집합 모델에서 사용되는 시각 어휘를 구성하기 위해 빈번하게 사용된다. 어휘 학습(Vocabulary Learning) 과정에서 기술자는 군집 중심으로부터의 거리(Distance from Cluster Center)에 따라 여러 그룹으로 분할(Partitioning)된다. 결과적으로 생성된 코드북(Codebook)은 서로 다른 이미지에서 추출된 지역 기술자가 비교 가능한 시각적 범주(Comparable Visual Category)에 할당될 수 있도록 하는 공유 기준 표현(Shared Reference Representation)을 제공한다.

어휘 구성(Vocabulary Construction) 이후 각각의 밀집 SIFT 기술자는 벡터 양자화(Vector Quantization)라고 하는 과정을 통해 가장 가까운 시각 단어(Nearest Visual Word)에 할당될 수 있다. 개별 시각 단어에 대한 할당 빈도(Assignment Frequency)는 히스토그램(Histogram)에 누적된다. 이러한 히스토그램은 추출된 지역 기술자의 개수가 아니라 어휘 크기(Vocabulary Size)에 대응하는 차원 수를 가진 고정 차원 이미지 임베딩(Fixed-dimensional Image Embedding)을 제공한다.

예를 들어 512개의 군집 중심을 포함하는 시각 어휘는 이미지가 수백 개 또는 수천 개의 밀집 SIFT 기술자를 포함하는지와 관계없이 512차원 시각 단어 집합 표현(512-dimensional Bag of Visual Words Representation)을 생성한다. 히스토그램 정규화(Histogram Normalization)는 기술자 개수 차이(Difference in Descriptor Count)의 영향을 감소시키며, 이를 통해 서로 다른 공간적 크기(Spatial Dimension)와 표본 추출 밀도를 가진 이미지가 공통 특징 공간(Common Feature Space) 내부에서 비교될 수 있도록 한다.

경성 할당(Hard Assignment)은 각각의 지역 기술자를 단일 시각 단어(Single Visual Word)에 매핑하며, 이 과정에서 인접한 어휘 요소(Nearby Vocabulary Element)에 대한 정보가 손실될 수 있다. 연성 할당(Soft Assignment)은 상대적 유사도(Relative Similarity)에 따라 여러 시각 단어에 기술자의 기여도(Descriptor Contribution)를 분산시킴으로써 이러한 한계를 해결한다. 이러한 접근 방식은 양자화 오차(Quantization Error)를 감소시키고 인접한 기술자 군집(Neighboring Descriptor Cluster) 사이의 경계 근처에서 표현 안정성(Representation Stability)을 향상시킬 수 있다.

전통적인 시각 단어 집합 표현의 근본적인 한계(Fundamental Limitation)는 명시적인 공간적 구성(Explicit Spatial Organization)이 손실된다는 점이다. 서로 다른 배열(Arrangement)에서 유사한 지역 구조를 포함하는 이미지는 비교 가능한 시각 단어 히스토그램(Comparable Visual Word Histogram)을 생성할 수 있다. 이러한 특성은 공간적 변위(Spatial Displacement)에 대해 일정 수준의 허용성(Tolerance)을 제공하지만, 시각적 구조의 상대적 위치(Relative Position)가 중요한 의미론적 정보(Semantic Information)를 포함하는 경우 인식 성능(Recognition Performance)을 감소시킬 수 있다.

공간 피라미드 매칭(Spatial Pyramid Matching, SPM)은 여러 해상도 수준(Resolution Level)에서 이미지를 공간 영역(Spatial Region)으로 분할함으로써 시각 단어 집합 모델을 확장한다. 각각의 영역 내부에서 별도의 시각 단어 히스토그램(Separate Visual Word Histogram)이 구성되며, 이후 통합된 표현(Unified Representation)으로 결합된다. 이러한 계층적 구성(Hierarchical Organization)은 지역 기술자 집계(Local Descriptor Aggregation)의 통계적 이점(Statistical Advantage)을 유지하면서 근사적인 공간적 관계(Approximate Spatial Relationship)를 보존한다.

일반적으로 VLAD로 약칭되는 지역적으로 집계된 기술자 벡터(Vector of Locally Aggregated Descriptors)는 단순한 시각 단어 빈도 계산(Visual Word Frequency Counting)보다 더욱 풍부한 정보를 제공하는 집계 메커니즘(Aggregation Mechanism)을 제공한다. VLAD는 각각의 군집에 할당된 기술자의 개수만을 기록하는 대신 지역 기술자와 해당 기술자가 할당된 군집 중심 사이의 차이를 설명하는 잔차 벡터(Residual Vector)를 누적한다. 이러한 잔차(Residual)는 지역 특징 분포(Local Feature Distribution)에 대한 추가적인 정보를 보존한다.

VLAD 표현(VLAD Representation)의 차원 수는 어휘 군집의 개수(Number of Vocabulary Clusters)와 기본 지역 기술자(Underlying Local Descriptor)의 차원 수에 의해 결정된다. 예를 들어 64개의 군집 중심과 128차원 밀집 SIFT 기술자를 결합하면 차원 축소 이전에 8192차원 임베딩(8192-dimensional Embedding)이 생성된다. 내부 정규화(Intra-normalization), 거듭제곱 정규화(Power Normalization), 전역 정규화(Global Normalization)는 이러한 집계 표현(Aggregated Representation)의 안정성(Stability)을 향상시킬 수 있다.

피셔 벡터 인코딩(Fisher Vector Encoding)은 지역 기술자 분포(Local Descriptor Distribution)에 대한 확률적 모델링(Probabilistic Modeling)을 기반으로 하는 또 다른 강력한 고전적 임베딩 기법을 제공한다. 가우시안 혼합 모델(Gaussian Mixture Model, GMM)은 일반적으로 대표적인 학습 이미지(Representative Training Image)에서 추출된 기술자의 분포를 특성화하기 위해 학습된다. 이후 각각의 이미지는 해당 이미지의 지역 기술자가 학습된 확률적 모델(Learned Probabilistic Model)과 어떻게 다른지를 설명하는 통계량(Statistic)을 통해 표현된다.

피셔 벡터(Fisher Vector)는 가우시안 구성 요소(Gaussian Component)의 평균(Mean) 및 분산(Variance)과 연관된 1차 통계량(First-order Statistic)과 2차 통계량(Second-order Statistic)을 빈번하게 통합한다. 이러한 통계량은 방향성 편차(Directional Deviation)와 분포적 변화(Distributional Variation)를 모두 특성화하기 때문에 시각 단어 히스토그램보다 더욱 풍부한 표현(Richer Representation)을 제공한다. 그러나 결과적인 임베딩은 고차원(High-dimensional)일 수 있으며, 모델 구성(Model Construction)과 특징 인코딩 과정에서 상당한 계산 자원(Computational Resource)을 요구할 수 있다.

희소 코딩(Sparse Coding)은 학습된 사전 요소(Learned Dictionary Element)의 조합을 통해 지역 이미지 기술자(Local Image Descriptor)를 표현하기 위한 대안적 프레임워크(Alternative Framework)를 제공한다. 희소 코딩은 각각의 기술자를 단일 시각 단어에 배타적으로 할당하는 대신 제한된 개수의 활성 사전 계수(Active Dictionary Coefficient)를 사용하여 해당 기술자를 표현한다. 이후 이러한 계수(Coefficient)는 풀링 연산(Pooling Operation)을 통해 집계되어 상호 보완적인 구조적 정보를 보존하는 이미지 수준 표현(Image-level Representation)을 구성할 수 있다.

밀집 SIFT에서 파생된 고전적 임베딩은 서포트 벡터 머신(Support Vector Machine, SVM), 로지스틱 회귀(Logistic Regression), 랜덤 포레스트(Random Forest), 최근접 이웃 분류기(Nearest-neighbor Classifier)와 같은 전통적인 기계학습 알고리즘과 통합될 수 있다. 집계된 기술자(Aggregated Descriptor)의 고정 차원 구성(Fixed-dimensional Organization)은 모델 학습(Model Training)과 평가(Evaluation)를 단순화한다. 서로 다른 인코딩 방법(Encoding Method)은 상당히 다른 통계적 분포(Statistical Distribution)를 생성하므로 적절한 특징 정규화(Feature Normalization)와 거리 측정 지표(Distance Metric)는 여전히 필수적이다.

이미지 검색 시스템(Image Retrieval System)에서 고전적 임베딩은 대규모 이미지 집합(Large Image Collection)이 시각적 유사도(Visual Similarity)에 따라 색인화(Indexing)되고 비교될 수 있도록 한다. 질의 이미지(Query Image)는 데이터베이스 이미지(Database Image)에 적용된 것과 동일한 기술자 추출(Descriptor Extraction), 어휘(Vocabulary), 인코딩 절차(Encoding Procedure)를 사용하여 변환된다. 이후 결과적인 임베딩 사이의 유사도 측정(Similarity Measurement)을 통해 관련된 질감(Texture), 객체(Object), 구조적 특성(Structural Characteristic)을 포함하는 후보 이미지(Candidate Image)를 식별할 수 있다.

밀집 SIFT의 실제 구현(Practical Implementation)은 규칙적으로 분포된 특징점(Regularly Distributed Keypoint)을 생성하고 해당 위치에서 SIFT 기술자를 계산하는 방식으로 OpenCV를 사용하여 구성할 수 있다. VLFeat의 밀집 SIFT 루틴(Dense SIFT Routine)과 같은 특화된 구현(Specialized Implementation)은 추가적인 계산 최적화(Computational Optimization)를 제공한다. scikit-learn과 같은 라이브러리(Library)는 후속 PCA 변환(PCA Transformation), 군집화(Clustering), 정규화(Normalization), 전통적인 기계학습 작업 흐름(Conventional Machine Learning Workflow)을 지원한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 밀집 SIFT와 고전적 임베딩은 표면 검사(Surface Inspection), 재료 분류(Material Classification), 부품 인식(Component Recognition), 시각적 품질 평가(Visual Quality Assessment)를 지원할 수 있다. 체계적인 기술자 추출(Systematic Descriptor Extraction)은 중요한 시각적 패턴(Important Visual Pattern)이 특징적인 특징점에 대응하지 않는 경우 특히 유용하다. 집계된 표현(Aggregated Representation)은 복잡한 질감 분포(Complex Texture Distribution)와 지역화된 구조적 변화(Localized Structural Variation)가 상대적으로 해석 가능한 통계적 모델(Interpretable Statistical Model)을 사용하여 분석될 수 있도록 한다.

밀집 SIFT의 계산적 한계(Computational Limitation)는 고해상도 이미지(High-resolution Image)를 처리하거나 다수의 공간 스케일(Spatial Scale)에 걸쳐 기술자를 추출할 때 점차 중요해진다. 기술자 생성(Descriptor Generation), 어휘 학습(Vocabulary Learning), 특징 인코딩, 집계는 상당한 처리 오버헤드(Processing Overhead)를 발생시킬 수 있다. 효율적인 표본 추출(Efficient Sampling), 차원 축소, 배치 처리(Batch Processing), 최적화된 그래디언트 계산(Optimized Gradient Calculation)은 표현 품질(Representation Quality)과 메모리 및 실행 요구 사항(Memory and Execution Requirement) 사이의 균형을 유지하는 데 도움을 준다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 밀집 SIFT 및 고전적 집계 방법(Classical Aggregation Method)과 여러 개념적 유사성(Conceptual Similarity)을 공유하는 학습된 특징 임베딩(Learned Feature Embedding)을 제공한다. 두 접근 방식은 모두 공간적으로 분포된 시각 정보(Spatially Distributed Visual Information)를 다차원 특징 표현(Multidimensional Feature Representation)으로 변환하며, 압축된 임베딩(Compact Embedding)을 구성하기 위해 집계 연산을 사용한다. 그러나 신경망(Neural Network)은 사전에 정의된 그래디언트 기술자(Predefined Gradient Descriptor)와 통계적 인코딩(Statistical Encoding)에만 의존하는 대신 데이터로부터 작업 의존적 특징 변환(Task-dependent Feature Transformation)을 직접 학습한다.

하이브리드 컴퓨터 비전 아키텍처(Hybrid Computer Vision Architecture)는 상호 보완적인 구조적 및 의미론적 정보(Complementary Structural and Semantic Information)를 활용하기 위해 밀집 SIFT 기술자와 학습된 신경망 임베딩(Learned Neural Embedding)을 결합할 수 있다. 수작업 기술자는 명시적인 그래디언트 분포(Explicit Gradient Distribution)와 지역 기하학적 특성(Local Geometric Characteristic)을 강조하는 반면, 학습된 임베딩은 더욱 추상적인 관계(Abstract Relationship)를 포착할 수 있다. 따라서 밀집 SIFT(Dense SIFT)와 고전적 임베딩 기법(Classical Embedding Technique)에 대한 이해는 현대 특징 추출(Modern Feature Extraction), 표현 학습(Representation Learning), 시각 인식 아키텍처(Visual Recognition Architecture)를 해석하기 위한 중요한 기반(Foundation)을 제공한다.

## 02.27 Filter Bank Architectures

![](images/image29.png){width="7.268055555555556in" height="7.268055555555556in"}

필터 뱅크 아키텍처(Filter Bank Architecture)는 입력 이미지(Input Image)로부터 상호 보완적인 시각 정보(Complementary Visual Information)를 추출하기 위해 여러 필터(Filter)를 체계적으로 구성하는 고전적 컴퓨터 비전(Classical Computer Vision)의 기본적인 접근 방식을 나타낸다. 단일 필터링 연산(Single Filtering Operation)에 의존하는 대신, 필터 뱅크(Filter Bank)는 이미지 내부의 서로 다른 공간 주파수(Spatial Frequency), 방향(Orientation), 스케일(Scale), 질감(Texture), 구조적 특성(Structural Property)을 특성화하는 응답 맵 집합(Response Map Collection)을 생성한다.

필터 뱅크의 기본 원리(Underlying Principle)는 복잡한 시각 정보(Complex Visual Information)가 단일 특징 추출 연산자(Single Feature Extraction Operator)를 통해 항상 충분하게 표현될 수 있는 것은 아니라는 점이다. 경계(Edge), 코너(Corner), 반복적 질감(Repetitive Texture), 평활 영역(Smooth Region), 방향성 구조(Directional Structure)는 서로 다른 공간적 특성(Spatial Characteristic)을 나타낸다. 다양한 필터 집합(Diverse Filter Collection)을 적용하면 이러한 특성을 특화된 응답 채널(Specialized Response Channel)로 분리할 수 있으며, 이를 통해 원본 이미지(Original Image)에 대한 더욱 풍부한 표현(Richer Representation)을 생성한다.

전통적인 필터 뱅크(Conventional Filter Bank)는 합성곱(Convolution) 또는 상관 연산(Correlation)을 통해 입력 이미지에 독립적으로 적용되는 여러 사전 정의된 커널(Predefined Kernel)로 구성된다. 각각의 커널은 수평 경계(Horizontal Edge), 수직 그래디언트(Vertical Gradient), 주기적 질감 패턴(Periodic Texture Pattern)과 같은 특정 이미지 특성(Particular Image Characteristic)에 선택적으로 응답하도록 설계된다. 결과적인 응답 맵(Response Map)은 지역 이미지 구조(Local Image Structure)의 서로 다른 측면을 설명하면서 공간 정보(Spatial Information)를 유지한다.

선형 필터 뱅크(Linear Filter Bank)의 기반이 되는 수학적 연산(Mathematical Operation)은 각각의 필터 커널(Filter Kernel)에 따라 인접한 픽셀값(Neighboring Pixel Value)의 가중합(Weighted Sum)을 계산하는 과정을 포함한다. 서로 다른 커널 계수(Kernel Coefficient)는 해당 응답의 공간적 특성(Spatial Characteristic)과 주파수 특성(Frequency Characteristic)을 결정한다. 여러 커널이 동일한 이미지에 적용되는 경우 결과적인 응답 집합(Response Collection)은 원래의 강도 표현(Original Intensity Representation)에 대한 다차원 변환(Multidimensional Transformation)으로 해석될 수 있다.

필터 뱅크 아키텍처는 서로 다른 공간 주파수 구성 요소(Spatial Frequency Component)를 특성화하기 위해 저역 통과 필터(Low-pass Filter), 고역 통과 필터(High-pass Filter), 대역 통과 필터(Bandpass Filter)를 빈번하게 통합한다. 저역 통과 필터는 완만하게 변화하는 강도 패턴(Slowly Varying Intensity Pattern)을 강조하는 반면, 고역 통과 필터는 급격한 전이(Abrupt Transition)와 미세한 구조적 세부 정보(Fine Structural Detail)에 응답한다. 대역 통과 필터는 중간 주파수 범위(Intermediate Frequency Range)를 선택적으로 포착하므로 특정 공간적 크기(Spatial Dimension)를 가진 반복적 질감과 구조를 분석하는 데 특히 유용하다.

방향 선택적 필터(Orientation-selective Filter)는 필터 뱅크 아키텍처의 또 다른 중요한 구성 요소(Important Component)를 제공한다. 이러한 필터는 특정 공간 방향(Particular Spatial Direction)에 정렬된 이미지 구조에 강하게 응답하도록 설계된다. 여러 방향의 필터를 통합함으로써 필터 뱅크는 수평(Horizontal), 수직(Vertical), 대각선(Diagonal), 중간 방향 패턴(Intermediate Directional Pattern)을 특성화할 수 있으며, 비등방성 질감(Anisotropic Texture)과 기하학적으로 구조화된 이미지 영역(Geometrically Structured Image Region)의 분석을 지원한다.

다중 스케일 필터 뱅크(Multi-scale Filter Bank)는 서로 다른 공간적 크기(Spatial Dimension) 또는 특징적 파장(Characteristic Wavelength)을 가진 커널을 통합함으로써 방향성 및 주파수 선택적 분석(Directional and Frequency-selective Analysis)을 확장한다. 작은 필터(Smaller Filter)는 미세한 세부 정보(Fine Detail)와 지역화된 강도 변화(Localized Intensity Variation)를 포착하는 반면, 큰 필터(Larger Filter)는 더욱 넓은 구조(Broader Structure)와 거친 질감 패턴(Coarse Texture Pattern)에 응답한다. 여러 스케일을 결합하면 크기가 상당히 달라지는 시각적 구조(Visual Structure)를 표현할 수 있다.

가우시안 미분 필터(Gaussian Derivative Filter)는 다중 스케일 및 다중 방향 필터 뱅크(Multi-scale and Multi-orientation Filter Bank)를 구성하기 위한 체계적인 기반(Systematic Foundation)을 제공한다. 1차 가우시안 미분(First-order Gaussian Derivative)은 방향성 강도 전이(Directional Intensity Transition)를 강조하는 반면, 2차 미분(Second-order Derivative)은 더욱 복잡한 지역 구조(Complex Local Structure)에 응답한다. 가우시안 표준편차(Gaussian Standard Deviation)를 조정하면 유효 공간 스케일(Effective Spatial Scale)을 제어할 수 있으며, 이를 통해 미분 응답(Derivative Response)이 점진적으로 서로 다른 이웃 영역 크기(Neighborhood Size)에 걸쳐 이미지 구조를 특성화할 수 있다.

가보르 필터 뱅크(Gabor Filter Bank)는 공간 및 주파수 결합 분석(Joint Spatial and Frequency Analysis)을 위해 널리 사용되는 아키텍처를 나타낸다. 각각의 가보르 필터(Gabor Filter)는 정현파 반송파(Sinusoidal Carrier)와 가우시안 포락선(Gaussian Envelope)을 결합하여 특정 공간 주파수와 방향에 대한 지역화된 응답(Localized Response)을 생성한다. 서로 다른 파장(Wavelength), 방향, 대역폭(Bandwidth)을 가진 가보르 필터 집합은 방향성 질감(Directional Texture)과 주기적 이미지 구조(Periodic Image Structure)에 대한 포괄적인 표현(Comprehensive Representation)을 제공한다.

복소수 가보르 필터(Complex-valued Gabor Filter)는 서로 다른 반송파 위상(Carrier Phase)에 대응하는 실수 응답 구성 요소(Real Response Component)와 허수 응답 구성 요소(Imaginary Response Component)를 생성할 수 있다. 크기 계산(Magnitude Calculation)을 통해 이러한 구성 요소를 결합하면 위상 변화(Phase Variation)에 상대적으로 덜 민감한 지역 에너지 표현(Local Energy Representation)이 생성된다. 이러한 표현은 질감 인식(Texture Recognition)이 정확한 공간적 정렬(Exact Spatial Alignment)보다 특정 주파수 및 방향 구성 요소(Frequency and Orientation Component)의 존재 여부에 더욱 크게 의존하는 경우 유용하다.

로스 질감 에너지 필터(Laws Texture Energy Filter)는 체계적으로 구성된 필터 뱅크의 또 다른 사례를 제공한다. 이러한 필터는 일반적으로 레벨(Level), 경계(Edge), 점(Spot), 파동(Wave), 잔물결(Ripple) 특성을 표현하는 1차원 커널(One-dimensional Kernel)의 조합으로부터 생성된다. 외적(Outer Product)을 통해 도출된 2차원 커널(Two-dimensional Kernel)은 상호 보완적인 질감 패턴(Complementary Texture Pattern)을 포착하며, 후속 지역 에너지 계산(Local Energy Calculation)은 공간적 이웃 영역(Spatial Neighborhood) 내부에서 해당 응답의 크기를 요약한다.

웨이블릿 필터 뱅크(Wavelet Filter Bank)는 이미지를 여러 주파수 부대역(Frequency Subband)으로 분해하기 위한 계층적 아키텍처(Hierarchical Architecture)를 제공한다. 저역 통과 및 고역 통과 필터링 연산(Low-pass and High-pass Filtering Operation)은 공간 차원(Spatial Dimension)을 따라 적용되며, 이후 다운샘플링(Downsampling)이 수행되는 경우가 많다. 선택된 부대역(Selected Subband)에 대한 반복적인 분해(Repeated Decomposition)는 점진적으로 서로 다른 공간 스케일에서 거친 근사 표현(Coarse Approximation)과 방향성 세부 정보(Directional Detail Information)를 특성화하는 다중 해상도 표현(Multi-resolution Representation)을 생성한다.

비감축 필터 뱅크(Undecimated Filter Bank)와 공간적 다운샘플링(Spatial Downsampling)을 통합하는 필터 뱅크 사이에는 중요한 차이가 존재한다. 비감축 아키텍처(Undecimated Architecture)는 개별 응답 맵의 공간 해상도(Spatial Resolution)를 보존하여 직접적인 비교(Direct Comparison)와 픽셀 수준 특징 융합(Pixel-level Feature Fusion)을 용이하게 한다. 다운샘플링 아키텍처(Downsampled Architecture)는 계산 및 메모리 요구량(Computational and Memory Requirement)을 감소시키지만, 표본 추출 정렬(Sampling Alignment), 에일리어싱(Aliasing), 공간적 위치 결정 정확도(Spatial Localization Accuracy)와 관련된 추가적인 고려 사항을 발생시킨다.

고전적 필터 뱅크 아키텍처(Classical Filter Bank Architecture)는 병렬 처리 구조(Parallel Processing Structure) 또는 계층적 처리 구조(Hierarchical Processing Structure)로 구성될 수 있다. 병렬 아키텍처(Parallel Architecture)는 여러 필터를 동일한 입력 이미지에 직접 적용하여 독립적인 응답 채널(Independent Response Channel)을 생성한다. 계층적 아키텍처(Hierarchical Architecture)는 이전에 생성된 표현(Previously Generated Representation)에 연속적인 필터링 연산(Successive Filtering Operation)을 적용하며, 이를 통해 여러 처리 단계(Processing Stage)에 걸쳐 점진적으로 더욱 복잡하거나 거친 구조적 정보(Coarse Structural Information)를 추출할 수 있다.

분리 가능 필터링(Separable Filtering)은 필터 뱅크 구현(Filter Bank Implementation)의 계산 복잡도(Computational Complexity)를 감소시키기 위한 중요한 메커니즘(Mechanism)을 제공한다. 2차원 커널이 두 개의 1차원 커널에 대한 외적으로 표현될 수 있는 경우, 필터링은 연속적인 수평 및 수직 연산(Successive Horizontal and Vertical Operation)을 통해 수행될 수 있다. 이러한 분해(Decomposition)는 산술 연산(Arithmetic Operation)의 개수를 감소시키며, 특히 큰 가우시안 필터(Large Gaussian Filter)와 미분 필터(Derivative Filter)에 유리하다.

필터 뱅크 설계(Filter Bank Design)에서는 커널 크기(Kernel Size), 공간 주파수, 방향 간격(Orientation Spacing), 대역폭, 응답 정규화(Response Normalization)를 신중하게 고려해야 한다. 지나치게 유사한 필터(Excessively Similar Filter)는 중복된 특징 채널(Redundant Feature Channel)을 생성할 수 있는 반면, 불충분한 필터 다양성(Insufficient Filter Diversity)은 중요한 시각적 특성이 표현되지 못하도록 할 수 있다. 효과적인 아키텍처(Effective Architecture)는 상호 보완적 정보의 포괄성(Complementary Information Coverage)과 계산 복잡도, 메모리 소비량(Memory Consumption), 후속 작업 요구 사항(Downstream Task Requirement) 사이에서 균형을 유지한다.

개별 필터의 응답 크기(Response Magnitude)는 커널 계수, 주파수 특성, 공간적 지지 영역(Spatial Support)의 차이로 인해 상당히 달라질 수 있다. 커널 정규화(Kernel Normalization)와 응답 정규화(Response Normalization)는 특징 채널(Feature Channel) 전체에 걸쳐 더욱 일관된 수치적 스케일(Consistent Numerical Scale)을 확립하는 데 도움을 준다. 목표 응용 분야(Intended Application)에 따라 정규화에는 평균 0 조정(Zero-mean Adjustment), 단위 에너지 스케일링(Unit-energy Scaling), 지역 대비 정규화(Local Contrast Normalization), 통계적 표준화(Statistical Standardization)가 포함될 수 있다.

원시 필터 응답(Raw Filter Response)은 지역적 강도 변화(Local Intensity Variation)의 방향 또는 위상을 설명하는 부호 있는 값(Signed Value)을 포함하는 경우가 많다. 절댓값(Absolute Value), 제곱 크기(Squared Magnitude), 지역 에너지 계산(Local Energy Calculation)을 포함하는 후속 변환(Subsequent Transformation)은 이러한 응답을 더욱 안정적인 구조적 측정값(Stable Structural Measurement)으로 변환할 수 있다. 변환 방법(Transformation Method)의 선택은 극성 정보(Polarity Information)를 보존할 것인지, 또는 특정 시각적 특성의 전체적인 강도(Overall Strength)를 강조할 것인지를 결정한다.

지역 풀링 연산(Local Pooling Operation)은 공간적 이웃 영역 내부의 구조적 정보를 요약하기 위해 필터 응답 맵(Filter Response Map)에 일반적으로 적용된다. 평균 풀링(Mean Pooling)은 평균 응답 강도(Average Response Strength)를 포착하고, 최대 풀링(Maximum Pooling)은 지배적인 구조(Dominant Structure)를 강조하며, 에너지 풀링(Energy Pooling)은 누적된 응답 크기(Accumulated Response Magnitude)를 측정한다. 이러한 연산은 개별 픽셀 수준 변동(Pixel-level Fluctuation)에 대한 민감도를 감소시키면서 작은 공간적 변위(Small Spatial Displacement)에 대한 허용성(Tolerance)을 향상시킬 수 있다.

필터 뱅크는 이미지 회전(Image Rotation)에 상대적으로 덜 민감한 표현을 생성하기 위해 방향 풀링(Orientation Pooling)을 통합할 수도 있다. 방향 채널(Orientation Channel)에 걸친 최대값 기반 집계(Maximum-based Aggregation) 또는 에너지 기반 집계(Energy-based Aggregation)는 정확한 방향이 고정된 상태로 유지될 필요 없이 방향성 구조의 존재 여부를 요약한다. 그러나 이미지 구조의 상대적 정렬(Relative Alignment)이 인식(Recognition)에 중요한 경우 방향 풀링은 유용한 방향성 정보(Directional Information)를 손실시킬 수 있다.

렁--말릭 필터 뱅크(Leung--Malik Filter Bank, LM)와 최대 응답 8 필터 뱅크(Maximum Response Eight Filter Bank, MR8)는 고전적 질감 분석 연산자(Classical Texture Analysis Operator)를 구성하는 서로 다른 전략을 보여준다. 전자는 여러 스케일과 방향에 걸쳐 다양한 가우시안 미분(Gaussian Derivative)과 등방성 필터(Isotropic Filter)를 결합하는 반면, 후자는 최대값 집계(Maximum Aggregation)를 통해 방향 의존적 응답(Orientation-dependent Response)의 차원을 감소시킨다. 이러한 아키텍처는 포괄적인 방향성 표현(Comprehensive Directional Representation)과 압축된 회전 강건 특징(Compact Rotationally Robust Feature) 사이의 상충 관계(Trade-off)를 보여준다.

조향 가능 필터 아키텍처(Steerable Filter Architecture)는 다수의 방향별 커널(Orientation-specific Kernel)을 독립적으로 평가하는 방식에 대한 더욱 유연한 대안(Flexible Alternative)을 제공한다. 임의의 방향(Arbitrary Orientation)에 대한 필터 응답은 사전에 정의된 기저 필터 집합(Predefined Set of Basis Filters)의 응답을 가중 결합(Weighted Combination)함으로써 합성될 수 있다. 이러한 특성은 적절하게 설계된 필터 계열(Filter Family)에 대해 중복된 합성곱 연산(Redundant Convolution Operation)을 감소시키면서 연속적인 방향 분석(Continuous Orientation Analysis)을 가능하게 한다.

필터 뱅크의 출력(Output)은 공간적 높이(Spatial Height), 공간적 너비(Spatial Width), 특징 채널(Feature Channel)을 포함하는 다차원 특징 텐서(Multidimensional Feature Tensor)로 구성될 수 있다. 각각의 채널은 특정 필터링 연산 또는 집계된 응답(Aggregated Response)에 대응한다. 이러한 구성은 상호 보완적인 시각적 특성 사이의 공간적 관계(Spatial Relationship)를 보존하며, 통계 분석(Statistical Analysis), 분류(Classification), 분할(Segmentation), 후속 특징 추출 단계(Subsequent Feature Extraction Stage)를 위한 구조화된 입력 표현(Structured Input Representation)을 제공한다.

고전적 질감 인식 시스템(Classical Texture Recognition System)은 필터 뱅크 응답을 압축된 통계적 표현(Compact Statistical Representation)으로 변환하는 경우가 많다. 지역 응답 벡터(Local Response Vector)는 텍스톤(Texton)이라고 알려진 대표적인 질감 요소(Representative Texture Element)를 구성하기 위해 군집화(Clustering)될 수 있으며, 영역별 히스토그램(Regional Histogram)은 해당 분포(Distribution)를 요약한다. 대안적으로 평균(Mean), 분산(Variance), 에너지(Energy), 고차 모멘트(Higher-order Moment)와 같은 통계적 측정값(Statistical Measurement)은 서로 다른 재료(Material)와 표면(Surface)에 연관된 응답 패턴(Response Pattern)을 특성화할 수 있다.

필터 뱅크의 실제 구현(Practical Implementation)은 NumPy, SciPy, OpenCV, scikit-image와 같은 수치 계산 및 컴퓨터 비전 라이브러리(Numerical Computing and Computer Vision Library)를 사용하여 개발될 수 있다. 이미지 경계(Image Boundary), 커널 정규화, 수치적 정밀도(Numerical Precision), 응답 크기(Response Dimension)에 대한 일관된 처리(Consistent Handling)는 필수적이다. 대규모 필터 뱅크(Large Filter Bank)는 분리 가능 합성곱(Separable Convolution), 주파수 영역 필터링(Frequency-domain Filtering), 병렬 처리(Parallel Processing), 하드웨어 가속(Hardware Acceleration)을 통해 추가적인 이점을 얻을 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 필터 뱅크 아키텍처는 표면 검사(Surface Inspection), 재료 분류(Material Classification), 결함 검출(Defect Detection), 구조적 패턴 인식(Structural Pattern Recognition)을 지원한다. 서로 다른 필터는 긁힘(Scratch), 균열(Crack), 반복적 질감, 지역화된 기하학적 이상(Localized Geometric Abnormality)을 강조할 수 있다. 물리적 결함 크기(Physical Defect Dimension)와 카메라 해상도(Camera Resolution)에 따라 적절한 스케일과 방향을 선택하면 해당 아키텍처가 작업 관련 정보(Task-relevant Information)를 더욱 효과적으로 포착할 수 있다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 고전적 필터 뱅크 아키텍처와 중요한 개념적 유사성(Conceptual Similarity)을 공유한다. 각각의 합성곱 계층(Convolutional Layer)은 여러 커널을 적용하여 상호 보완적인 특징 맵(Complementary Feature Map)을 생성하며, 이는 수작업 필터 뱅크(Handcrafted Filter Bank)의 병렬 구성(Parallel Organization)과 유사하다. 그러나 신경망 커널(Neural Network Kernel)은 사전에 결정된 수학적 함수(Predetermined Mathematical Function)와 수동으로 선택된 매개변수(Manually Selected Parameter)를 통해서만 정의되는 것이 아니라 최적화(Optimization)를 통해 학습된다.

하이브리드 컴퓨터 비전 아키텍처(Hybrid Computer Vision Architecture)는 명시적인 구조적 지식(Explicit Structural Knowledge)을 데이터 기반 특징 추출(Data-driven Feature Extraction)에 통합하기 위해 사전 정의된 필터 뱅크(Predefined Filter Bank)와 학습된 합성곱 표현(Learned Convolutional Representation)을 결합할 수 있다. 수작업 필터(Handcrafted Filter)는 경계, 주파수, 방향, 질감에 대한 상호 보완적인 정보를 제공할 수 있는 반면, 학습된 필터(Learned Filter)는 작업 의존적 패턴(Task-dependent Pattern)을 포착한다. 이러한 결합은 학습 데이터(Training Data)가 제한적이거나 도메인 특화 시각적 특성(Domain-specific Visual Characteristic)이 충분히 이해된 경우 특히 가치가 있다.

궁극적으로 필터 뱅크 아키텍처(Filter Bank Architecture)는 복잡한 시각 정보를 상호 보완적인 특징 채널로 분해하기 위한 체계적인 프레임워크(Systematic Framework)를 확립한다. 공간 필터링(Spatial Filtering), 주파수 선택성(Frequency Selectivity), 방향 분석(Orientation Analysis), 다중 스케일 처리(Multi-scale Processing), 응답 정규화(Response Normalization), 특징 집계(Feature Aggregation)의 통합은 고전적 컴퓨터 비전(Classical Computer Vision), 수작업 특징 공학(Handcrafted Feature Engineering), 현대 합성곱 신경망 아키텍처(Modern Convolutional Neural Network Architecture)를 위한 중요한 개념적 기반(Conceptual Foundation)을 제공한다.

## 02.28 Leung Malik and MR8 Filter Banks

![](images/image30.png){width="7.268055555555556in" height="7.268055555555556in"}

렁--말릭(Leung--Malik, LM) 필터 뱅크와 최대 응답 8(Maximum Response Eight, MR8) 필터 뱅크는 고전적 컴퓨터 비전(Classical Computer Vision)에서 질감 분석(Texture Analysis)과 재료 인식(Material Recognition)을 위해 개발된 영향력 있는 수작업 특징 추출 아키텍처(Handcrafted Feature Extraction Architecture)이다. 두 아키텍처는 여러 스케일(Scale)과 방향(Orientation)에 걸쳐 지역 이미지 구조(Local Image Structure)를 특성화하기 위해 공간 필터 집합(Spatial Filter Collection)을 사용한다. 두 아키텍처의 주요 차이점은 방향성 필터 응답(Directional Filter Response)을 유지하거나 집계(Aggregation)하는 방식에 있다.

질감 인식(Texture Recognition)은 서로 다른 통계적 및 구조적 특성(Statistical and Structural Characteristic)을 나타내는 표면(Surface)을 구별할 수 있는 표현(Representation)을 요구한다. 유사한 강도 분포(Intensity Distribution)가 상당히 다른 공간적 배열(Spatial Arrangement)에 대응할 수 있으므로 개별 픽셀 강도(Individual Pixel Intensity)만으로는 충분하지 않은 경우가 많다. 필터 뱅크 응답(Filter Bank Response)은 지역 경계(Local Edge), 방향성 패턴(Directional Pattern), 강도 전이(Intensity Transition), 특징적 공간 스케일(Characteristic Spatial Scale)을 포착함으로써 이러한 한계를 해결한다.

렁--말릭 필터 뱅크(Leung--Malik Filter Bank)는 다차원 필터 응답(Multidimensional Filter Response)으로부터 도출된 대표적인 지역 구조적 패턴(Representative Local Structural Pattern)인 텍스톤(Texton)을 사용하는 질감 표현 프레임워크(Texture Representation Framework) 내에서 개발되었다. 이러한 아키텍처는 방향 선택적 가우시안 미분 필터(Orientation-selective Gaussian Derivative Filter)와 회전 대칭 필터(Rotationally Symmetric Filter)를 결합한다. 이러한 결합은 질감이 있는 이미지 영역(Textured Image Region) 내부의 방향성 구조(Directional Structure)와 비방향성 강도 변화(Non-directional Intensity Variation)를 동시에 특성화할 수 있도록 한다.

표준 LM 필터 뱅크(Standard LM Filter Bank)는 상호 보완적인 그룹(Complementary Group)으로 구성된 48개의 필터를 포함한다. 여기에는 18개의 1차 가우시안 미분 필터(First-order Gaussian Derivative Filter), 18개의 2차 가우시안 미분 필터(Second-order Gaussian Derivative Filter), 8개의 가우시안 라플라시안 필터(Laplacian of Gaussian Filter, LoG), 4개의 가우시안 평활화 필터(Gaussian Smoothing Filter)가 포함된다. 이러한 필터는 여러 공간 스케일(Spatial Scale), 미분 차수(Derivative Order), 방향 구성(Orientation Configuration)에 걸쳐 지역 이미지 특성(Local Image Characteristic)에 대한 다양한 표현을 제공한다.

LM 필터 뱅크의 방향 선택적 부분(Orientation-selective Portion)은 각각의 미분 차수에 대해 6개의 방향과 3개의 스케일에서 평가되는 길쭉한 가우시안 미분 커널(Elongated Gaussian Derivative Kernel)로 구성된다. 1차 미분(First-order Derivative)은 경계 형태의 강도 전이(Edge-like Intensity Transition)를 강조하는 반면, 2차 미분(Second-order Derivative)은 막대 형태 및 능선 형태의 구조(Bar-like and Ridge-like Structure)에 응답한다. 이러한 필터의 길쭉한 공간적 지지 영역(Elongated Spatial Support)은 방향 선택성(Directional Selectivity)을 향상시키고 선호 방향(Preferred Orientation)을 따라 구조적 연속성(Structural Continuity)을 포착한다.

LM 필터 뱅크의 회전 대칭 부분(Rotationally Symmetric Portion)은 서로 다른 스케일에서 평가되는 가우시안 평활화 필터와 가우시안 라플라시안 필터를 포함한다. 가우시안 필터(Gaussian Filter)는 지역 강도 평균(Local Intensity Average)과 거친 이미지 구조(Coarse Image Structure)를 특성화하는 반면, 가우시안 라플라시안 필터는 블롭 형태의 구조(Blob-like Structure)와 지역화된 전이(Localized Transition)에 연관된 강도 변화(Intensity Variation)에 응답한다. 이러한 응답은 가우시안 미분 필터에 의해 추출된 방향성 정보(Directional Information)를 보완한다.

전체 LM 필터 뱅크(Complete LM Filter Bank)를 이미지에 적용하면 48개의 응답 맵(Response Map)이 생성되며, 각각의 맵은 특정 필터링 응답(Particular Filtering Response)의 공간적 분포(Spatial Distribution)를 설명한다. 각각의 유효한 공간적 위치(Valid Spatial Location)에서 해당 응답값(Response Value)을 연결(Concatenation)하여 48차원 특징 벡터(48-dimensional Feature Vector)를 구성할 수 있다. 이러한 벡터는 전통적인 특징점 검출(Conventional Keypoint Detection)에 의존하지 않으면서 지역 이미지 이웃 영역(Local Image Neighborhood)에 대한 상세한 수치적 표현(Numerical Representation)을 제공한다.

LM 표현(LM Representation)은 서로 다른 방향과 연관된 개별 응답(Individual Response)을 유지함으로써 후속 분석(Subsequent Analysis)에서 방향성 정보를 명시적으로 사용할 수 있도록 한다. 이러한 특성은 질감 범주(Texture Category)가 해당 구조적 요소(Structural Element)의 정렬(Alignment)에 따라 구별되는 경우 특히 가치가 있다. 그러나 이미지를 회전시키면 방향 채널(Orientation Channel) 사이에서 응답이 재분배(Redistribution)될 수 있으므로 이러한 표현은 질감 방향(Texture Orientation)의 변화에 민감할 수 있다.

최대 응답 8 필터 뱅크(Maximum Response Eight Filter Bank, MR8)는 질감이 있는 표면(Textured Surface)에 대해 더욱 압축되고 회전에 강건한 표현(Compact and Rotation-robust Representation)을 제공하기 위해 개발되었다. 이러한 아키텍처는 방향 선택적 필터 그룹(Group of Orientation-selective Filters) 내부의 가장 강한 응답(Strongest Response)이 정확한 방향을 유지하지 않고도 지역 구조의 존재 여부(Presence of Local Structure)를 특성화할 수 있다는 원리를 따른다. 이러한 접근 방식은 방향별 최대 풀링(Orientation-wise Maximum Pooling)을 통해 특징 차원 수(Feature Dimensionality)를 감소시킨다.

표준 MR8 아키텍처(Standard MR8 Architecture)는 38개의 필터 집합을 입력 이미지(Input Image)에 적용한다. 여기에는 3개의 스케일과 6개의 방향에서 1차 및 2차 가우시안 미분을 사용하여 구성된 18개의 경계 필터(Edge Filter)와 18개의 막대 필터(Bar Filter)가 포함된다. 가우시안 필터와 가우시안 라플라시안 필터로 구성된 두 개의 추가적인 회전 대칭 필터는 상호 보완적인 강도 정보(Intensity Information)와 구조적 정보(Structural Information)를 제공한다.

미분 차수와 공간 스케일의 각각의 조합(Combination)에 대해 MR8은 6개의 방향 채널에 걸쳐 최대 응답(Maximum Response)을 선택한다. 따라서 경계 필터의 3개 스케일은 3개의 집계된 응답 맵(Aggregated Response Map)을 생성하며, 막대 필터의 3개 스케일은 추가적인 3개의 맵을 생성한다. 이러한 6개의 방향 풀링 맵(Orientation-pooled Map)을 두 개의 등방성 응답(Isotropic Response)과 결합하면 최종적인 8차원 MR8 표현(Eight-dimensional MR8 Representation)이 생성된다.

최대 응답 집계(Maximum Response Aggregation)는 회전된 이미지 구조(Rotated Image Structure)가 서로 다른 방향 선택적 필터를 활성화하면서도 비교 가능한 최대 응답(Comparable Maximum Response)을 생성할 수 있기 때문에 회전에 대한 민감도(Rotation Sensitivity)를 감소시킨다. 그럼에도 불구하고 표준 MR8 표현은 임의의 이미지 변환(Arbitrary Image Transformation)에서 완전한 회전 불변성(Perfect Rotational Invariance)을 보장하지 않는다. 이산적 방향 표본 추출(Discrete Orientation Sampling), 커널 이산화(Kernel Discretization), 보간(Interpolation), 경계 효과(Boundary Effect)는 결과적인 특징값(Feature Value)에 변화를 발생시킬 수 있다.

LM과 MR8 사이의 차원 수 차이(Dimensionality Difference)는 계산 측면에서 중요한 영향을 미친다. LM은 공간적 위치마다 48개의 특징 구성 요소(Feature Component)를 생성하는 반면, MR8은 방향 풀링(Orientation Pooling) 이후 단지 8개의 구성 요소만을 유지한다. 이러한 출력 차원 수의 6분의 1 수준으로의 감소(Sixfold Reduction in Output Dimensionality)는 특징 저장 공간 요구량(Feature Storage Requirement)을 감소시키며, 후속 군집화(Clustering), 통계적 모델링(Statistical Modeling), 분류(Classification), 유사도 측정 연산(Similarity Measurement Operation)의 효율성을 향상시킬 수 있다.

압축된 출력 표현(Compact Output Representation)에도 불구하고 MR8은 최대 응답 집계 이전에 기반이 되는 방향 선택적 필터(Underlying Orientation-selective Filter)를 평가해야 한다. 따라서 유지되는 특징 채널(Feature Channel)의 개수를 감소시킨다고 해서 초기 합성곱 비용(Initial Convolution Cost)이 비례적으로 감소하는 것은 아니다. 효율적인 구현(Efficient Implementation)은 필터 평가 복잡도(Filter Evaluation Complexity), 중간 응답 저장 공간(Intermediate Response Storage), 후속 특징 처리(Downstream Feature Processing)의 계산 요구량(Computational Requirement)을 구분해야 한다.

방향성 정보의 보존(Preservation) 또는 제거(Elimination)는 두 아키텍처 사이의 근본적인 상충 관계(Fundamental Trade-off)를 나타낸다. LM은 상세한 방향성 응답 분포(Directional Response Distribution)를 유지하므로 질감 정렬(Texture Alignment)이 판별적 정보(Discriminative Information)를 포함하는 응용 분야에 적합하다. MR8은 명시적인 방향 의존성(Explicit Orientation Dependence)을 억제하므로 재료가 지배적인 방향 정렬(Dominant Directional Alignment)과 독립적으로 인식되어야 하는 경우 유리하다.

두 필터 뱅크는 통계적 질감 인식(Statistical Texture Recognition)에서 텍스톤(Texton)의 개념과 밀접하게 연관된다. 텍스톤은 다차원 필터 응답 공간(Multidimensional Filter Response Space) 내부에서 식별되는 반복적인 지역 구조적 패턴(Recurring Local Structural Pattern)을 표현한다. 대표적인 학습 이미지(Representative Training Image)에서 추출된 응답 벡터(Response Vector)를 군집화함으로써 서로 다른 질감 범주에 걸쳐 발생하는 전형적인 지역 구조(Typical Local Structure)를 특성화하는 유한한 텍스톤 집합(Finite Texton Collection)을 구성할 수 있다.

K-평균 군집화(K-means Clustering)는 LM 또는 MR8 응답 벡터로부터 텍스톤 어휘(Texton Vocabulary)를 구성하기 위해 일반적으로 사용된다. 각각의 군집 중심(Cluster Center)은 개별 픽셀 강도 또는 수동으로 지정된 기하학적 패턴(Manually Specified Geometric Pattern)이 아니라 특징적인 필터 응답 조합(Characteristic Combination of Filter Responses)을 표현한다. 결과적으로 생성된 어휘(Vocabulary)는 지역 이미지 구조가 통계적으로 대표적인 질감 요소(Statistically Representative Texture Element)에 할당될 수 있도록 하는 공유 기준 공간(Shared Reference Space)을 확립한다.

텍스톤 어휘를 구성한 이후 각각의 지역 필터 응답 벡터(Local Filter Response Vector)는 가장 가까운 군집 중심(Nearest Cluster Center)에 할당될 수 있다. 개별 텍스톤에 대한 할당 빈도(Assignment Frequency)는 이미지 또는 선택된 영역(Selected Region) 내부의 질감 분포(Texture Distribution)를 표현하는 히스토그램(Histogram)에 누적된다. 히스토그램 정규화(Histogram Normalization)는 서로 다른 개수의 픽셀 또는 표본 추출된 응답 벡터(Sampled Response Vector)를 포함하는 영역 사이의 비교를 가능하게 한다.

텍스톤 히스토그램(Texton Histogram)은 전통적인 분류 및 검색 알고리즘(Conventional Classification and Retrieval Algorithm)과 통합될 수 있는 고정 차원 표현(Fixed-dimensional Representation)을 제공한다. 질감 히스토그램(Texture Histogram) 사이의 유사도(Similarity)는 유클리드 거리(Euclidean Distance), 카이제곱 거리(Chi-square Distance), 히스토그램 교차(Histogram Intersection), 기타 적절한 측정 지표(Suitable Measurement)를 사용하여 평가될 수 있다. 이러한 통계적 표현(Statistical Representation)은 질감의 정체성(Texture Identity)이 정확한 공간적 배열보다 반복적인 지역 구조에 의존하는 경우 특히 유용하다.

텍스톤 어휘를 구성하기 이전에 개별 필터 응답의 통계적 특성(Statistical Property)을 고려해야 한다. 서로 다른 필터는 미분 차수, 공간 스케일, 커널 정규화(Kernel Normalization)에 따라 상당히 다른 응답 크기(Response Magnitude)를 생성할 수 있다. 적절한 정규화(Normalization)가 적용되지 않으면 큰 응답 크기를 가진 채널(High-magnitude Channel)이 거리 계산(Distance Calculation)을 지배할 수 있으며, 군집화 과정에서 유용한 정보를 포함하는 다른 구조적 특성(Informative Structural Characteristic)의 기여도(Contribution)를 감소시킬 수 있다.

필터 정규화(Filter Normalization)는 커널 에너지(Kernel Energy)의 조정, 불필요한 평균 응답(Unwanted Mean Response)의 제거 또는 학습 데이터(Training Data)에서 획득한 통계량(Statistic)을 사용한 특징 채널의 표준화(Standardization)를 포함할 수 있다. 가우시안 미분 필터와 라플라시안 필터(Laplacian Filter)는 일반적으로 의도된 미분 특성(Intended Differential Property)을 보존하기 위해 신중한 처리가 필요하다. 정규화 절차(Normalization Procedure)는 어휘 구성(Vocabulary Construction), 모델 학습(Model Training), 검증(Validation), 추론(Inference) 사이에서도 일관되게 유지되어야 한다.

스케일 선택(Scale Selection)은 LM 및 MR8 필터 뱅크의 효과성(Effectiveness)을 결정하는 데 중요한 역할을 한다. 작은 필터(Smaller Filter)는 미세한 질감(Fine Texture)과 좁은 강도 전이(Narrow Intensity Transition)에 응답하는 반면, 큰 필터(Larger Filter)는 더욱 넓은 구조적 패턴(Broader Structural Pattern)을 특성화한다. 적절한 스케일 구성(Scale Configuration)은 이미지 해상도(Image Resolution), 물리적 픽셀 간격(Physical Pixel Spacing), 분석 대상인 표면 구조(Surface Structure) 또는 재료 특성(Material Characteristic)의 예상 크기(Expected Dimension)를 반영해야 한다.

경계 처리(Boundary Handling)는 큰 필터 커널(Large Filter Kernel)을 디지털 이미지(Digital Image)에 적용할 때 고려해야 하는 또 다른 실용적인 사항이다. 제로 패딩(Zero Padding), 반사 패딩(Reflection Padding), 복제 패딩(Replication Padding)은 이미지 경계(Image Border) 근처에서 서로 다른 응답을 생성할 수 있다. 이러한 차이는 지역 특징 벡터(Local Feature Vector)와 질감 히스토그램에 영향을 미칠 수 있으므로 재현 가능한 필터 뱅크 파이프라인(Reproducible Filter Bank Pipeline)을 구성하고 서로 다른 조건에서 이미지를 비교할 때 일관된 경계 처리(Consistent Boundary Processing)가 필요하다.

가보르 필터 뱅크(Gabor Filter Bank)와 비교하여 LM 및 MR8은 정현파 주파수 선택적 커널(Sinusoidal Frequency-selective Kernel)보다 가우시안 미분과 등방성 필터링(Isotropic Filtering)을 통해 이미지 구조를 주로 특성화한다. 가보르 필터(Gabor Filter)는 명시적인 주파수 및 방향 결합 선택성(Joint Frequency and Orientation Selectivity)을 제공하는 반면, 가우시안 미분 필터는 지역 미분 구조(Local Differential Structure)를 강조한다. 이러한 상호 보완적 특성(Complementary Property)은 각 아키텍처가 서로 다른 질감 특성과 인식 요구 사항(Recognition Requirement)에 적합하도록 한다.

LM 및 MR8의 실제 구현(Practical Implementation)은 사전에 정의된 스케일과 방향에서 가우시안 미분 커널을 생성함으로써 NumPy, SciPy, OpenCV를 사용하여 구성할 수 있다. 각각의 커널은 공간 합성곱(Spatial Convolution)을 통해 적용되며, 이후 응답 정규화(Response Normalization)와 특징 채널 구성(Feature Channel Organization)이 수행된다. MR8의 경우 방향별 최대 응답 집계(Orientation-wise Maximum Aggregation)는 각각의 미분 차수와 스케일 구성에 대해 별도로 수행된다.

효율적인 필터 뱅크 구현(Efficient Filter Bank Implementation)은 적용 가능한 경우 분리 가능 필터링(Separable Filtering), 병렬 합성곱(Parallel Convolution), 최적화된 수치 연산(Optimized Numerical Operation)을 활용할 수 있다. 회전된 비등방성 미분 커널(Rotated Anisotropic Derivative Kernel)은 더욱 일반적인 2차원 필터링(Two-dimensional Filtering) 또는 적절한 기저 분해(Basis Decomposition)를 요구할 수 있다. 고해상도 이미지(High-resolution Image)의 경우 응답 채널을 순차적으로 처리하고 방향별 최대값(Orientation Maximum)을 갱신하면 최종 MR8 표현을 변경하지 않으면서 중간 메모리 소비량(Intermediate Memory Consumption)을 감소시킬 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 LM 및 MR8 필터 뱅크는 재료 분류(Material Classification), 표면 검사(Surface Inspection), 질감 분할(Texture Segmentation), 결함 인식(Defect Recognition)을 지원할 수 있다. LM은 긁힘(Scratch), 가공 흔적(Machining Mark), 방향성 표면 구조(Directional Surface Structure)를 정렬 방향에 따라 구별해야 하는 경우 특히 유용하다. MR8은 부품 방향(Component Orientation)이나 카메라 회전(Camera Rotation)의 변화에도 재료의 외관(Material Appearance)을 지속적으로 인식할 수 있어야 하는 경우 유리하다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 다중 채널 합성곱(Multi-channel Convolution), 계층적 특징 추출(Hierarchical Feature Extraction), 풀링 연산(Pooling Operation)을 통해 LM 및 MR8과 개념적 유사성(Conceptual Similarity)을 공유한다. 그러나 고전적 필터 뱅크(Classical Filter Bank)는 사전에 정의된 수학적 커널(Predefined Mathematical Kernel)을 사용하는 반면, 신경망(Neural Network)은 학습 데이터로부터 필터를 직접 학습한다. MR8 방향 풀링은 추가적인 학습 매개변수(Learned Parameter)를 요구하지 않으면서 아키텍처 수준의 집계(Architectural Aggregation)가 일정 수준의 불변성(Invariance)을 도입할 수 있음을 보여준다.

궁극적으로 렁--말릭 필터 뱅크(Leung--Malik Filter Bank)와 MR8 필터 뱅크는 복잡한 시각적 질감(Complex Visual Texture)을 표현하기 위한 두 가지 상호 보완적인 전략(Complementary Strategy)을 보여준다. LM은 포괄적인 다중 스케일 및 다중 방향 특징 추출(Comprehensive Multi-scale and Multi-orientation Feature Extraction)을 강조하는 반면, MR8은 최대 응답 집계를 통해 표현의 압축성(Compactness)과 회전 강건성(Rotational Robustness)을 강조한다. 이러한 아키텍처에 대한 이해는 고전적 질감 인식(Classical Texture Recognition), 불변 특징 공학(Invariant Feature Engineering), 현대 합성곱 표현 학습(Modern Convolutional Representation Learning)을 위한 중요한 기반(Foundation)을 제공한다.

## 02.29 Steerable Filters

![](images/image31.png){width="7.268055555555556in" height="7.268055555555556in"}

조향 가능 필터(Steerable Filter)는 사전에 정의된 기저 필터(Basis Filter)의 조합을 통해 임의의 방향(Arbitrary Orientation)에서 이미지 구조(Image Structure)를 분석하도록 설계된 특수한 공간 필터링 연산자(Spatial Filtering Operator)의 한 종류를 나타낸다. 선택된 각각의 방향에 대해 별도의 필터링 연산(Filtering Operation)을 요구하는 전통적인 방향성 필터 뱅크(Conventional Directional Filter Bank)와 달리, 조향 가능 필터는 제한된 개수의 기저 응답(Basis Response)에 대한 가중 결합(Weighted Combination)을 사용하여 방향 의존적 응답(Orientation-dependent Response)을 합성한다.

조향 가능 필터링(Steerable Filtering)의 근본적인 동기(Fundamental Motivation)는 시각적 구조(Visual Structure)가 사전에 정의된 방향성 커널(Predefined Directional Kernel)과 정확하게 일치하지 않는 방향에서 빈번하게 나타난다는 점이다. 경계(Edge), 능선(Ridge), 윤곽선(Contour), 반복적 질감(Repetitive Texture)은 연속적으로 변화하는 각도 특성(Continuously Varying Angular Characteristic)을 나타낼 수 있다. 조향 가능 필터는 가능한 모든 방향에 대해 독립적으로 구성된 커널을 요구하지 않으면서 연속적인 방향 분석(Continuous Orientation Analysis)을 가능하게 함으로써 이러한 한계를 해결한다.

필터의 회전된 형태(Rotated Version)가 유한한 기저 필터 집합(Finite Set of Basis Filters)의 선형 결합(Linear Combination)으로 표현될 수 있는 경우 해당 필터는 조향 가능(Steerable)하다고 간주된다. 이러한 결합의 계수(Coefficient)는 목표 회전 각도(Desired Rotation Angle)와 필터 계열(Filter Family)의 수학적 특성(Mathematical Property)에 의존한다. 이러한 관계는 반복적인 공간 합성곱(Repeated Spatial Convolution) 대신 이전에 계산된 응답(Previously Computed Response)의 조합을 통해 방향 의존적 필터링(Orientation-dependent Filtering)을 수행할 수 있도록 한다.

1차 가우시안 미분 필터(First-order Gaussian Derivative Filter)는 조향 가능 필터링의 대표적인 사례(Representative Example)를 제공한다. 가우시안 함수(Gaussian Function)의 수평 미분(Horizontal Derivative)과 수직 미분(Vertical Derivative)은 임의의 방향에서 방향 미분(Directional Derivative)을 합성할 수 있는 두 개의 기저 필터를 형성한다. 선택된 각도에서의 응답은 해당 각도의 코사인(Cosine)으로 가중된 수평 응답(Horizontal Response)과 사인(Sine)으로 가중된 수직 응답(Vertical Response)을 결합함으로써 획득된다.

이러한 수학적 관계(Mathematical Relationship)는 연속적으로 미분 가능한 이미지 강도 함수(Continuously Differentiable Image Intensity Function)의 방향 미분으로부터 도출된다. 수평 및 수직 그래디언트 구성 요소(Horizontal and Vertical Gradient Component)는 좌표축(Coordinate Axis)을 따라 발생하는 강도 변화(Intensity Variation)를 설명하는 반면, 이러한 구성 요소의 가중 결합은 선택된 방향을 따라 발생하는 변화를 결정한다. 따라서 단지 두 개의 초기 필터링 연산(Initial Filtering Operation)만을 사용하여 각도 영역(Angular Domain) 내에서 연속적인 방향 분석을 수행할 수 있다.

1차 가우시안 미분의 조향 가능성(Steerability)은 전통적인 그래디언트 크기(Gradient Magnitude) 및 방향 계산(Orientation Calculation)과 직접적인 연관성을 제공한다. 그래디언트 크기는 최대 방향 미분 응답(Maximum Directional Derivative Response)을 나타내는 반면, 그래디언트 방향(Gradient Orientation)은 해당 최대값과 연관된 방향을 식별한다. 조향 가능 필터링은 지배적인 그래디언트 방향(Dominant Gradient Direction)뿐만 아니라 원하는 임의의 방향에서도 응답을 평가할 수 있도록 함으로써 이러한 관계를 일반화(Generalization)한다.

2차 가우시안 미분 필터(Second-order Gaussian Derivative Filter)는 조향 가능 분석(Steerable Analysis)을 더욱 복잡한 지역 이미지 구조(Complex Local Image Structure)로 확장한다. 2차 방향 미분(Second-order Directional Derivative)은 수평 2차 미분(Horizontal Second Derivative), 수직 2차 미분(Vertical Second Derivative), 수평-수직 혼합 미분(Mixed Horizontal-vertical Derivative)으로부터 합성될 수 있다. 이러한 결합 계수(Combination Coefficient)는 선택된 방향과 연관된 코사인 제곱항(Squared Cosine Term), 사인 제곱항(Squared Sine Term), 사인과 코사인의 곱(Product of Sine and Cosine)을 포함한다.

2차 조향 가능 필터(Second-order Steerable Filter)는 능선(Ridge), 골짜기(Valley), 길쭉한 구조(Elongated Structure), 지역 곡률 특성(Local Curvature Characteristic)을 분석하는 데 특히 유용하다. 주로 강도 전이(Intensity Transition)를 강조하는 1차 미분(First-order Derivative)과 달리, 2차 미분(Second-order Derivative)은 그래디언트 장(Gradient Field) 자체의 변화를 설명한다. 이러한 특성은 선(Line), 경계(Boundary), 지역화된 기하학적 변화(Localized Geometric Variation)와 연관된 구조적 패턴(Structural Pattern)을 더욱 상세하게 특성화할 수 있도록 한다.

고차 가우시안 미분(Higher-order Gaussian Derivative) 역시 조향 가능 필터 계열(Steerable Filter Family)로 구성될 수 있다. n차로 미분된 등방성 가우시안(Isotropic Gaussian)의 경우 적절하게 선택된 n+1개의 편미분(Partial Derivative)을 포함하는 기저(Basis)는 동일한 차수의 임의 방향 미분을 합성하기에 충분하다. 미분 차수(Derivative Order)를 증가시키면 검출 가능한 구조적 특성(Detectable Structural Characteristic)의 범위가 확장되지만, 잡음(Noise)과 수치적 근사 오차(Numerical Approximation Error)에 대한 민감도(Sensitivity) 역시 증가한다.

조향 가능성의 수학적 기반(Mathematical Foundation)은 각주파수 분해(Angular Frequency Decomposition)와 밀접하게 관련된다. 유한한 개수의 각도 조화 성분(Angular Harmonic)을 가지는 필터는 해당 조화 성분과 연관된 기저 함수(Basis Function)의 조합을 통해 표현될 수 있다. 이러한 필터를 회전시키면 완전히 독립적인 커널을 요구하는 대신 결합 계수가 변경되며, 이를 통해 연속적으로 조향 가능한 필터 계열(Continuously Steerable Filter Family)을 구성하기 위한 체계적인 프레임워크(Systematic Framework)가 제공된다.

조향 가능 필터의 중요한 계산적 이점(Computational Advantage)은 공간 합성곱(Spatial Convolution)과 방향 합성(Orientation Synthesis)을 분리한다는 점이다. 기저 필터 응답(Basis Filter Response)은 입력 이미지(Input Image)에 대해 한 번 계산된 이후 여러 방향의 응답을 생성하기 위해 재사용된다. 가중 결합은 일반적으로 반복적인 2차원 합성곱(Two-dimensional Convolution)보다 적은 연산을 요구하므로 이러한 아키텍처(Architecture)는 밀집 방향 분석(Dense Directional Analysis)의 효율성을 상당히 향상시킬 수 있다.

큰 필터 커널(Large Filter Kernel)이나 다수의 방향 표본(Orientation Sample)이 요구되는 경우 계산적 이점은 특히 중요해진다. 전통적인 방향성 필터 뱅크는 수십 개의 방향에 대해 별도의 합성곱 연산을 수행할 수 있는 반면, 조향 가능 아키텍처(Steerable Architecture)는 더욱 작은 기저 집합(Smaller Basis Set)으로부터 비교 가능한 응답을 합성할 수 있다. 실제 가속 효과(Actual Acceleration)는 필터 차수(Filter Order), 커널 크기(Kernel Dimension), 기저 크기(Basis Size), 평가되는 방향의 개수(Number of Evaluated Orientations)에 의존한다.

조향 가능 필터는 여러 공간 스케일(Spatial Scale)에서 기저 필터를 구성함으로써 다중 스케일 분석(Multi-scale Analysis)과 결합될 수 있다. 가우시안 표준편차(Gaussian Standard Deviation)는 미분 필터(Derivative Filter)의 공간적 범위(Spatial Extent)를 제어하여 미세한 구조(Fine Structure)와 더욱 넓은 패턴(Broader Pattern)이 독립적으로 분석될 수 있도록 한다. 따라서 다중 스케일 조향 가능 필터링(Multi-scale Steerable Filtering)은 연속적인 방향과 여러 특징적 공간 크기(Characteristic Spatial Dimension)에 걸쳐 지역 이미지 특성(Local Image Characteristic)에 대한 통합된 표현(Unified Representation)을 제공한다.

스케일 정규화(Scale Normalization)는 서로 다른 공간 스케일에서 획득된 조향 가능 미분 응답(Steerable Derivative Response)을 비교할 때 중요하다. 기본 이미지 구조(Underlying Image Structure)가 유사하게 유지되는 경우에도 가우시안 평활화(Gaussian Smoothing)가 증가함에 따라 미분 크기(Derivative Magnitude)는 일반적으로 변화한다. 미분값에 적절한 스케일 의존적 계수(Scale-dependent Factor)를 곱하면 비교 가능한 응답 크기(Comparable Response Magnitude)를 확립하는 데 도움이 되며, 특징적 방향(Characteristic Orientation)과 구조적 스케일(Structural Scale)을 더욱 신뢰성 있게 식별할 수 있다.

방향 추정(Orientation Estimation)은 조향 가능 필터링의 주요 응용 분야(Principal Application) 중 하나를 나타낸다. 후보 각도(Candidate Angle)에 걸쳐 합성된 응답(Synthesized Response)을 평가하거나 해당 응답의 극값(Extremum)을 해석적으로 결정(Analytical Determination)함으로써 지역 이미지 구조의 지배적 방향(Dominant Orientation)을 추정할 수 있다. 이러한 추정값(Estimate)은 방향성 질감(Directional Texture)의 특성화, 지역 기술자(Local Descriptor)의 정렬, 길쭉한 객체(Elongated Object)의 식별, 방향 민감형 특징 표현(Orientation-sensitive Feature Representation)의 구성에 유용하다.

조향 가능 필터는 합성된 방향에 걸친 집계(Aggregation)를 통해 회전 불변 특징 추출(Rotation-invariant Feature Extraction)을 지원할 수도 있다. 최대 응답(Maximum Response), 각도 에너지(Angular Energy), 기타 방향 독립적 통계량(Orientation-independent Statistic)은 절대적인 방향 정렬(Absolute Directional Alignment)을 보존하지 않으면서 구조적 강도(Structural Strength)를 요약할 수 있다. 그러나 이러한 집계는 유용한 방향성 정보(Directional Information)를 손실시킬 수 있으므로 불변성(Invariance)과 방향 민감도(Directional Sensitivity) 사이의 선택은 목표 인식 작업(Intended Recognition Task)에 의존한다.

회전 등변성(Rotation Equivariance)은 조향 가능 표현(Steerable Representation)에 대한 상호 보완적인 관점(Complementary Perspective)을 제공한다. 등변 표현(Equivariant Representation)은 방향 정보를 제거하는 대신 입력 이미지가 회전할 때 예측 가능한 방식으로 변환된다. 조향 가능 기저 응답(Steerable Basis Response)은 이상적인 연속 영역 조건(Ideal Continuous-domain Condition)에서 이러한 구조화된 변환(Structured Transformation)을 나타낼 수 있으며, 이를 통해 방향성 관계(Directional Relationship)가 후속 기하학적 추론(Geometric Reasoning)과 특징 처리(Feature Processing)에 지속적으로 활용될 수 있다.

직교 위상 필터 쌍(Quadrature Filter Pair)은 상호 보완적인 위상 특성(Complementary Phase Characteristic)을 가진 필터를 결합함으로써 조향 가능 분석을 확장한다. 짝대칭 필터(Even-symmetric Filter)는 능선 형태의 구조(Ridge-like Structure)에 강하게 응답할 수 있는 반면, 홀대칭 필터(Odd-symmetric Filter)는 경계 형태의 전이(Edge-like Transition)를 강조한다. 제곱 크기(Squared Magnitude) 또는 에너지 계산(Energy Calculation)을 통해 이러한 응답을 결합하면 지역 위상 변화(Local Phase Variation)에 상대적으로 덜 민감하고 구조적 강도를 더욱 잘 나타내는 측정값(Measurement)을 생성할 수 있다.

조향 가능 피라미드(Steerable Pyramid)는 조향 가능 필터링과 계층적 다중 해상도 이미지 분해(Hierarchical Multi-resolution Image Decomposition)를 통합한다. 이러한 아키텍처는 여러 공간 스케일에 걸쳐 이미지를 주파수 선택적 부대역(Frequency-selective Subband)과 방향 선택적 부대역(Orientation-selective Subband)으로 분리한다. 제한된 방향성 부대역(Directional Subband) 집합을 사용하는 전통적인 분리 가능 웨이블릿 분해(Conventional Separable Wavelet Decomposition)와 달리, 조향 가능 피라미드는 유연한 각도 분석(Flexible Angular Analysis)을 제공하며 중간 방향(Intermediate Orientation)에서의 응답 합성을 지원한다.

조향 가능 피라미드는 일반적으로 연속적인 해상도 수준(Successive Resolution Level)으로 구성된 저역 통과 필터(Low-pass Filter), 고역 통과 필터(High-pass Filter), 방향성 대역 통과 필터(Oriented Bandpass Filter)를 사용하여 구성된다. 각각의 수준은 선택된 공간 주파수 범위(Spatial Frequency Range) 내에서 방향성 세부 정보(Directional Detail)를 포착하는 반면, 나머지 저주파 정보(Low-frequency Information)는 더욱 거친 해상도(Coarser Resolution)에서 처리된다. 적절한 필터 설계(Filter Design)는 분해된 표현(Decomposed Representation)으로부터 이미지 복원(Image Reconstruction)을 가능하게 하지만, 중복성(Redundancy)으로 인해 저장 공간 요구량(Storage Requirement)이 증가할 수 있다.

전통적인 가보르 필터 뱅크(Conventional Gabor Filter Bank)와 비교하여 조향 가능 필터는 기저 분해(Basis Decomposition)를 통한 효율적인 방향 합성(Efficient Orientation Synthesis)을 강조한다. 가보르 필터(Gabor Filter)는 지역화된 주파수 및 방향 선택성(Localized Frequency and Orientation Selectivity)을 제공하지만, 일반적으로 작은 유한 기저(Small Finite Basis)를 사용하여 정확하게 조향될 수 있는 것은 아니다. 그럼에도 불구하고 적절한 각도 근사(Angular Approximation)와 특수한 필터 구성(Specialized Filter Construction)을 통해 가보르와 유사한 주파수 특성(Gabor-like Frequency Characteristic)을 조향 가능 표현과 결합할 수 있다.

렁--말릭 필터 뱅크(Leung--Malik Filter Bank, LM)와 최대 응답 8 필터 뱅크(Maximum Response Eight Filter Bank, MR8)는 다중 방향 질감 분석(Multi-orientation Texture Analysis)에 대한 관련 접근 방식을 보여준다. 이러한 아키텍처는 이산적인 각도(Discrete Angle)에서 사전에 정의된 방향성 필터를 평가하는 반면, 조향 가능 필터링은 적합한 필터 계열에 대해 표본 추출된 방향(Sampled Orientation) 사이의 응답을 합성할 수 있다. 조향 가능 기저 구성(Steerable Basis Construction)과 방향 풀링(Orientation Pooling)을 결합하면 각도 유연성(Angular Flexibility)을 향상시키고 중복된 필터링 연산(Redundant Filtering Operation)을 감소시킬 수 있는 기회가 제공된다.

조향 가능 필터의 실제 구현(Practical Implementation)은 가우시안 미분 기저 커널(Gaussian Derivative Basis Kernel)을 생성하고 합성곱을 통해 해당 응답을 계산함으로써 NumPy, SciPy, OpenCV를 사용하여 구성할 수 있다. 이후 방향 의존적 계수 함수(Orientation-dependent Coefficient Function)를 적용하여 이러한 응답 맵(Response Map)을 결합한다. 일관된 좌표 규약(Coordinate Convention), 각도 정의(Angular Definition), 커널 정규화(Kernel Normalization), 경계 처리(Boundary Handling)는 신뢰할 수 있는 방향성 측정값(Reliable Directional Measurement)을 획득하기 위해 필수적이다.

디지털 구현(Digital Implementation)은 연속적인 필터 함수(Continuous Filter Function)가 이산적인 픽셀 격자(Discrete Pixel Grid) 위에서 표본 추출되어야 하므로 근사 오차(Approximation Error)를 발생시킨다. 커널 절단(Kernel Truncation), 불충분한 공간 해상도(Insufficient Spatial Resolution), 보간(Interpolation)은 회전 일관성(Rotational Consistency)과 응답 정확도(Response Accuracy)에 영향을 미칠 수 있다. 적절한 커널 지지 영역(Kernel Support), 가우시안 평활화, 수치적 정밀도(Numerical Precision), 알려진 방향에서의 합성 구조(Synthetic Structure)를 사용한 검증(Validation)은 결과적인 표현의 신뢰성(Reliability)을 평가하는 데 도움을 준다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 조향 가능 필터는 긁힘 검출(Scratch Detection), 균열 분석(Crack Analysis), 표면 검사(Surface Inspection), 방향성 질감 특성화(Directional Texture Characterization)를 지원할 수 있다. 연속적으로 변화하는 방향을 분석할 수 있는 능력은 결함(Defect)이 예측하기 어려운 각도(Unpredictable Angle)에서 나타나는 경우 특히 유용하다. 다중 스케일 구현(Multi-scale Implementation)은 검사 대상 부품(Inspected Component)에 걸쳐 결함 너비(Defect Width), 구조적 연속성(Structural Continuity), 물리적 크기(Physical Dimension)의 차이를 추가적으로 수용할 수 있다.

조향 가능 필터는 의료 영상(Medical Imaging), 원격 탐사(Remote Sensing), 로봇 인지(Robotic Perception)에도 기여한다. 방향성 응답(Directional Response)은 혈관(Blood Vessel), 길쭉한 해부학적 구조(Elongated Anatomical Structure), 도로(Road), 지질학적 구조(Geological Formation), 환경 경계(Environmental Boundary)를 특성화할 수 있다. 효율적인 응답 합성을 지원하면서 방향 정보를 보존함으로써 조향 가능 아키텍처는 분할(Segmentation), 구조적 측정(Structural Measurement), 기하학적 분석(Geometric Analysis), 공간적 추론(Spatial Reasoning)을 위한 유용한 특징을 제공한다.

현대 합성곱 신경망(Modern Convolutional Neural Network, CNN)은 학습된 표현(Learned Representation)과 회전 등변 아키텍처(Rotation-equivariant Architecture)를 통해 조향 가능 필터링의 원리를 확장한다. 조향 가능 합성곱 신경망(Steerable Convolutional Network)은 수학적 변환 규칙(Mathematical Transformation Rule)에 따라 학습된 커널(Learned Kernel)을 제약함으로써 특징 맵(Feature Map)이 입력 회전에 대해 예측 가능한 방식으로 응답할 수 있도록 한다. 이러한 아키텍처는 방향 민감형 작업(Orientation-sensitive Task)에서 데이터 효율성(Data Efficiency)과 일반화 성능(Generalization Performance)을 향상시킬 수 있는 기하학적 귀납 편향(Geometric Inductive Bias)을 통합한다.

하이브리드 컴퓨터 비전 시스템(Hybrid Computer Vision System)은 명시적인 방향성 정보(Explicit Directional Information)를 데이터 기반 인식 파이프라인(Data-driven Recognition Pipeline)에 통합하기 위해 고전적 조향 가능 필터(Classical Steerable Filter)와 학습된 합성곱 특징(Learned Convolutional Feature)을 결합할 수 있다. 사전에 정의된 기저 응답은 지역 기하학(Local Geometry)에 대한 해석 가능한 측정값(Interpretable Measurement)을 제공하는 반면, 학습된 표현은 더욱 복잡한 의미론적 관계(Semantic Relationship)를 포착한다. 이러한 결합은 수작업 특징 공학(Handcrafted Feature Engineering)을 현대 기하학적 딥러닝(Modern Geometric Deep Learning) 및 구조화된 시각 표현(Structured Visual Representation)과 연결한다.

궁극적으로 조향 가능 필터(Steerable Filter)는 연속적인 방향 분석(Continuous Orientation Analysis), 효율적인 방향성 필터링(Efficient Directional Filtering), 다중 스케일 표현(Multi-scale Representation), 기하학적으로 일관된 특징 추출(Geometrically Consistent Feature Extraction)을 위한 수학적 프레임워크(Mathematical Framework)를 확립한다. 압축된 기저 집합(Compact Basis Set)으로부터 회전된 응답(Rotated Response)을 합성할 수 있는 능력은 수학적 구조(Mathematical Structure)가 고전적 및 현대 컴퓨터 비전 아키텍처(Classical and Modern Computer Vision Architecture) 전반에서 의미 있는 시각 정보(Meaningful Visual Information)를 보존하면서 계산적 중복성(Computational Redundancy)을 감소시킬 수 있음을 보여준다.
