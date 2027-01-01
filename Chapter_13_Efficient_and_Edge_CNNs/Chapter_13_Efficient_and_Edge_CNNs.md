**Volume 20. Convolutional Neural Networks**


# 13. Efficient and Edge CNNs

## 13.00 Why Efficient CNNs Matter

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Convolutional Neural Networks (CNNs) have achieved remarkable performance in image classification, object detection, semantic segmentation, and visual recognition. However, high predictive accuracy alone does not guarantee practical usefulness. Real-world applications frequently operate under strict limitations involving computational resources, memory capacity, power consumption, processing latency, and hardware availability. Efficient CNNs address these limitations by balancing predictive performance with operational requirements.

Traditional CNN development has often emphasized increasing network depth, channel width, and architectural complexity to improve representation learning. Although larger networks can capture more sophisticated visual patterns, they generally require greater computational resources. This approach becomes problematic when models must operate on embedded systems, mobile devices, industrial cameras, autonomous robots, or other resource-constrained computing platforms.

Edge AI refers to the execution of artificial intelligence algorithms close to the location where data is generated. Instead of transmitting every captured image to a remote cloud server, an edge computing device performs inference locally. This approach can reduce communication latency, network bandwidth consumption, and dependency on external infrastructure. Efficient CNNs provide an important foundation for implementing practical edge-based visual intelligence.

Inference latency is one of the most important factors determining the practical value of CNNs. Latency represents the time required to process an input and produce a prediction. In industrial automation, autonomous navigation, and robotic manipulation, delayed predictions may become irrelevant because the physical environment continuously changes. Efficient CNN architectures help perception systems generate actionable information within operational time constraints.

Throughput represents another essential performance characteristic. While latency measures the processing time of an individual input, throughput describes the number of inputs processed within a specific period. Computer vision applications involving multiple cameras or continuous video streams require sufficient throughput to prevent processing backlogs. Efficient CNNs allow computing platforms to handle more visual information without necessarily increasing hardware resources.

Computational complexity is commonly evaluated using floating-point operations (FLOPs) and multiply-accumulate operations (MACs). These measurements estimate the arithmetic workload associated with neural network execution. Reducing unnecessary operations can improve computational efficiency, but theoretical complexity does not always correspond directly to actual inference speed. Hardware architecture, memory access, operator implementation, and execution parallelism also influence performance.

Model size and parameter count are particularly important when deploying CNNs on devices with limited storage and memory. Large models require additional space for storing learned weights and may generate substantial intermediate activation tensors during inference. Efficient architectures reduce these requirements through carefully designed convolutional blocks, channel dimensions, and feature representations, enabling deployment on smaller computing platforms.

Memory bandwidth frequently becomes a significant bottleneck in CNN inference. Neural networks repeatedly transfer weights, input tensors, and intermediate feature maps between memory and processing units. These transfers consume time and energy, sometimes exceeding the cost of arithmetic operations. Consequently, efficient CNN design must consider not only computational complexity but also data movement, memory locality, and intermediate tensor dimensions.

Energy efficiency is especially important for battery-powered devices, mobile robots, unmanned aerial vehicles, and continuously operating sensor systems. Excessive computational workloads increase electrical power consumption and reduce operating duration. Efficient CNNs can lower the energy required for visual perception, allowing available battery capacity to support additional functions such as locomotion, communication, environmental sensing, and decision-making.

Thermal management represents another practical consideration in edge computing. Sustained neural network execution generates heat, which must be dissipated to maintain stable hardware operation. Embedded devices frequently have limited cooling capabilities because of physical dimensions, environmental conditions, or enclosure requirements. Efficient CNNs can reduce thermal stress and help prevent performance degradation caused by thermal throttling during continuous inference.

Architectural optimization provides a fundamental approach to improving CNN efficiency. Instead of applying conventional convolution operations uniformly throughout a network, efficient architectures introduce specialized computational blocks. Depthwise separable convolution, grouped convolution, bottleneck structures, and pointwise convolution reduce redundant computation while preserving important spatial and channel relationships within learned feature representations.

Depthwise separable convolution decomposes conventional convolution into independent spatial filtering and subsequent channel mixing. Depthwise convolution processes individual input channels separately, while pointwise convolution combines information across channels using 1 × 1 kernels. This decomposition can substantially reduce parameter counts and arithmetic operations, making it particularly useful in lightweight CNN architectures designed for mobile and embedded applications.

Architectures such as SqueezeNet, MobileNet, ShuffleNet, and EfficientNet demonstrate different approaches to computational efficiency. SqueezeNet emphasizes parameter reduction, MobileNet utilizes lightweight convolutional structures, and ShuffleNet improves channel communication within efficient grouped operations. EfficientNet introduces coordinated scaling of network depth, width, and input resolution to achieve improved accuracy and computational efficiency.

Model compression provides an additional strategy for adapting existing CNN architectures to resource-constrained environments. Rather than designing a lightweight network entirely from the beginning, compression techniques modify a trained model to reduce its resource requirements. Pruning, quantization, and knowledge distillation are representative methods that can preserve useful learned representations while decreasing computational or storage overhead.

Pruning removes weights, channels, filters, or other network components that contribute relatively little to predictive performance. Unstructured pruning introduces sparsity by eliminating individual weights, whereas structured pruning removes larger architectural components. Structured pruning often provides more practical acceleration on conventional hardware because it produces smaller dense computational structures that existing inference engines can execute efficiently.

Quantization reduces the numerical precision used to represent neural network weights and activations. Conventional CNN implementations frequently utilize 32-bit floating-point values, while optimized inference systems may employ FP16 or INT8 representations. Reduced precision can decrease memory consumption, improve computational throughput, and lower energy requirements when the target hardware provides appropriate acceleration capabilities.

Knowledge distillation transfers information from a larger teacher network to a smaller student network. Instead of learning exclusively from ground-truth labels, the student can also learn from the teacher\'s output distributions or intermediate representations. This approach may improve the predictive performance of compact CNNs, helping lightweight models retain useful semantic knowledge without reproducing the complete computational structure of larger architectures.

Hardware-aware optimization recognizes that CNN efficiency depends on the interaction between neural network architecture and the target computing platform. CPUs, GPUs, neural processing units, and dedicated AI accelerators support different execution patterns and numerical formats. An architecture that performs efficiently on one platform may perform poorly on another. Therefore, model selection should incorporate actual hardware characteristics and deployment requirements.

Deployment frameworks and inference optimization engines provide mechanisms for converting trained CNNs into hardware-compatible execution formats. ONNX facilitates model representation and interoperability across supported frameworks, while TensorRT optimizes neural network inference for compatible NVIDIA hardware. Graph optimization, operator fusion, precision conversion, and kernel selection can improve runtime performance without requiring complete architectural redesign.

Efficient CNN development requires a comprehensive evaluation methodology that extends beyond conventional accuracy measurements. Classification accuracy, detection mean average precision, and segmentation metrics should be considered alongside inference latency, throughput, peak memory usage, model size, power consumption, and thermal stability. These measurements reveal whether a model satisfies both predictive and operational requirements under representative deployment conditions.

The relationship between accuracy and computational efficiency is commonly described as an accuracy-efficiency trade-off. Increasing model capacity may improve recognition performance but also increase resource consumption. Conversely, excessive compression may remove essential representational capabilities. The objective is not necessarily to construct the smallest possible CNN, but to identify an architecture that achieves sufficient predictive reliability within defined resource constraints.

In industrial computer vision, efficient CNNs enable continuous inspection of manufactured products, defect detection, dimensional analysis, and automated classification. Production lines often require predictions to be generated before objects reach subsequent processing stages. Lightweight models can support high-speed inspection while reducing infrastructure costs. However, optimization must preserve sensitivity to small defects and other operationally significant visual characteristics.

In robotics and Physical AI, efficient CNNs contribute directly to the perception-action loop. Robots must interpret visual observations while simultaneously performing localization, mapping, sensor fusion, motion planning, and control. A computationally expensive perception model may consume resources required by these additional processes. Efficient CNNs help distribute available computing capacity across multiple functions while supporting responsive autonomous behavior.

Efficient local inference can also improve system autonomy and data privacy. Processing images directly on edge devices reduces the need to transmit sensitive visual information to external servers. Systems can continue performing essential perception tasks during network interruptions, provided that the necessary models and computational resources remain available locally. Nevertheless, local processing must still be supported by appropriate security and data governance mechanisms.

At the system level, efficient CNNs can reduce the total cost of ownership associated with artificial intelligence deployment. Smaller computational requirements may enable less expensive hardware, lower electricity consumption, simplified cooling systems, and reduced communication infrastructure. These benefits become increasingly significant when visual intelligence must be deployed across hundreds or thousands of distributed devices operating continuously over extended periods.

Ultimately, efficient CNNs represent a transition from accuracy-centered neural network development toward resource-aware AI engineering. Their importance arises from the need to transform visual recognition capabilities into reliable, scalable, and economically sustainable systems. Understanding model complexity, depthwise separable convolution, pruning, quantization, inference optimization, and edge deployment establishes the foundation for implementing CNNs in practical environments.

합성곱 신경망(Convolutional Neural Networks, CNNs)은 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation), 시각적 인식(Visual Recognition) 분야에서 뛰어난 성능을 달성해 왔다. 그러나 높은 예측 정확도(Predictive Accuracy)만으로 실제 활용 가치가 보장되는 것은 아니다. 실제 환경의 응용 시스템은 연산 자원(Computational Resources), 메모리 용량(Memory Capacity), 전력 소비(Power Consumption), 처리 지연 시간(Processing Latency), 하드웨어 가용성(Hardware Availability)과 관련된 엄격한 제약 조건에서 작동하는 경우가 많다. 효율적인 CNN(Efficient CNNs)은 예측 성능과 운영 요구사항 사이의 균형을 유지함으로써 이러한 제약을 해결한다.

전통적인 CNN 개발은 표현 학습(Representation Learning)의 성능을 향상하기 위해 네트워크 깊이(Network Depth), 채널 너비(Channel Width), 아키텍처 복잡도(Architectural Complexity)를 증가시키는 데 집중해 왔다. 더 큰 네트워크는 더욱 정교한 시각적 패턴을 학습할 수 있지만, 일반적으로 더 많은 연산 자원을 요구한다. 이러한 접근 방식은 모델이 임베디드 시스템(Embedded Systems), 모바일 장치(Mobile Devices), 산업용 카메라(Industrial Cameras), 자율 로봇(Autonomous Robots) 및 기타 자원 제약형 컴퓨팅 플랫폼(Resource-Constrained Computing Platforms)에서 작동해야 할 때 문제가 된다.

엣지 AI(Edge AI)는 데이터가 생성되는 위치에 가까운 곳에서 인공지능 알고리즘을 실행하는 것을 의미한다. 원격 클라우드 서버(Remote Cloud Server)로 모든 이미지를 전송하는 대신, 엣지 컴퓨팅 장치(Edge Computing Device)가 로컬에서 추론(Inference)을 수행한다. 이러한 접근 방식은 통신 지연 시간(Communication Latency), 네트워크 대역폭(Network Bandwidth) 사용량, 외부 인프라에 대한 의존성을 줄일 수 있다. 효율적인 CNN은 실용적인 엣지 기반 시각 지능(Edge-Based Visual Intelligence)을 구현하기 위한 중요한 기반을 제공한다.

추론 지연 시간(Inference Latency)은 CNN의 실질적인 가치를 결정하는 가장 중요한 요소 중 하나이다. 지연 시간은 하나의 입력 데이터를 처리하고 예측 결과를 생성하는 데 필요한 시간을 의미한다. 산업 자동화(Industrial Automation), 자율 주행(Autonomous Navigation), 로봇 조작(Robotic Manipulation)에서는 물리적 환경이 지속적으로 변화하기 때문에 예측 결과가 늦게 생성되면 그 정보는 더 이상 유효하지 않을 수 있다. 효율적인 CNN 아키텍처는 지각 시스템(Perception Systems)이 운영 시간 제약 내에서 실행 가능한 정보를 생성하도록 지원한다.

처리량(Throughput)은 또 다른 중요한 성능 특성이다. 지연 시간이 개별 입력의 처리 시간을 측정한다면, 처리량은 특정 시간 동안 처리할 수 있는 입력 데이터의 수를 나타낸다. 여러 대의 카메라 또는 연속적인 비디오 스트림을 처리하는 컴퓨터 비전 응용 시스템은 처리 작업이 누적되는 현상을 방지하기 위해 충분한 처리량을 확보해야 한다. 효율적인 CNN은 반드시 하드웨어 자원을 증가시키지 않더라도 컴퓨팅 플랫폼이 더 많은 시각 정보를 처리할 수 있도록 한다.

연산 복잡도(Computational Complexity)는 일반적으로 부동소수점 연산(Floating-Point Operations, FLOPs)과 곱셈 누산 연산(Multiply-Accumulate Operations, MACs)을 사용하여 평가한다. 이러한 측정값은 신경망 실행에 필요한 산술 연산량을 추정한다. 불필요한 연산을 줄이면 연산 효율성을 향상할 수 있지만, 이론적인 복잡도가 실제 추론 속도와 항상 직접적으로 일치하는 것은 아니다. 하드웨어 아키텍처(Hardware Architecture), 메모리 접근(Memory Access), 연산자 구현(Operator Implementation), 실행 병렬성(Execution Parallelism)도 성능에 영향을 미친다.

모델 크기(Model Size)와 파라미터 수(Parameter Count)는 저장 공간과 메모리 용량이 제한된 장치에 CNN을 배포할 때 특히 중요하다. 대규모 모델은 학습된 가중치를 저장하기 위해 더 많은 공간이 필요하며, 추론 과정에서 상당한 크기의 중간 활성화 텐서(Intermediate Activation Tensors)를 생성할 수 있다. 효율적인 아키텍처는 합성곱 블록(Convolutional Blocks), 채널 차원(Channel Dimensions), 특징 표현(Feature Representations)을 신중하게 설계하여 이러한 요구사항을 줄이고 소형 컴퓨팅 플랫폼에서도 모델을 실행할 수 있도록 한다.

메모리 대역폭(Memory Bandwidth)은 CNN 추론에서 중요한 병목 현상(Bottleneck)이 되는 경우가 많다. 신경망은 가중치(Weights), 입력 텐서(Input Tensors), 중간 특징 맵(Intermediate Feature Maps)을 메모리와 연산 장치 사이에서 반복적으로 이동시킨다. 이러한 데이터 전송은 시간과 에너지를 소비하며, 경우에 따라 산술 연산 자체보다 더 큰 비용을 발생시킨다. 따라서 효율적인 CNN 설계에서는 연산 복잡도뿐만 아니라 데이터 이동(Data Movement), 메모리 지역성(Memory Locality), 중간 텐서의 크기도 고려해야 한다.

에너지 효율성(Energy Efficiency)은 배터리로 작동하는 장치, 모바일 로봇, 무인 항공기(Unmanned Aerial Vehicles), 지속적으로 작동하는 센서 시스템에서 특히 중요하다. 과도한 연산 작업은 전력 소비를 증가시키고 작동 시간을 단축한다. 효율적인 CNN은 시각적 지각(Visual Perception)에 필요한 에너지를 줄여, 사용 가능한 배터리 용량을 이동, 통신, 환경 감지, 의사결정과 같은 추가 기능에 활용할 수 있도록 한다.

열 관리(Thermal Management)는 엣지 컴퓨팅에서 고려해야 할 또 다른 실질적인 요소이다. 지속적인 신경망 실행은 열을 발생시키며, 안정적인 하드웨어 작동을 유지하기 위해서는 이를 적절히 방출해야 한다. 임베디드 장치는 물리적 크기, 환경 조건 또는 인클로저(Enclosure) 설계상의 제약으로 인해 냉각 능력이 제한되는 경우가 많다. 효율적인 CNN은 열적 부담(Thermal Stress)을 줄이고 지속적인 추론 과정에서 열 스로틀링(Thermal Throttling)으로 인해 성능이 저하되는 현상을 방지하는 데 도움을 줄 수 있다.

아키텍처 최적화(Architectural Optimization)는 CNN 효율성을 향상하는 근본적인 접근 방식이다. 기존의 합성곱 연산을 네트워크 전체에 동일하게 적용하는 대신, 효율적인 아키텍처는 특수하게 설계된 연산 블록을 도입한다. 깊이별 분리 합성곱(Depthwise Separable Convolution), 그룹 합성곱(Grouped Convolution), 병목 구조(Bottleneck Structures), 점별 합성곱(Pointwise Convolution)은 학습된 특징 표현에서 중요한 공간적 관계와 채널 간 관계를 유지하면서 중복 연산을 줄인다.

깊이별 분리 합성곱(Depthwise Separable Convolution)은 기존 합성곱 연산을 독립적인 공간 필터링(Spatial Filtering)과 후속 채널 혼합(Channel Mixing) 과정으로 분해한다. 깊이별 합성곱(Depthwise Convolution)은 입력 채널을 개별적으로 처리하고, 점별 합성곱(Pointwise Convolution)은 1 × 1 커널을 사용하여 채널 간 정보를 결합한다. 이러한 분해 방식은 파라미터 수와 산술 연산량을 상당히 줄일 수 있으므로 모바일 및 임베디드 응용을 위한 경량 CNN 아키텍처(Lightweight CNN Architectures)에 특히 유용하다.

SqueezeNet, MobileNet, ShuffleNet, EfficientNet과 같은 아키텍처는 연산 효율성을 확보하기 위한 다양한 접근 방식을 보여준다. SqueezeNet은 파라미터 감소(Parameter Reduction)에 중점을 두고, MobileNet은 경량 합성곱 구조(Lightweight Convolutional Structures)를 활용하며, ShuffleNet은 효율적인 그룹 연산을 통해 채널 간 정보 전달(Channel Communication)을 개선한다. EfficientNet은 네트워크 깊이, 너비, 입력 해상도(Input Resolution)를 통합적으로 조정하는 복합 스케일링(Compound Scaling)을 도입하여 정확도와 연산 효율성을 함께 향상한다.

모델 압축(Model Compression)은 기존 CNN 아키텍처를 자원 제약형 환경에 적합하도록 조정하는 추가적인 전략이다. 처음부터 경량 네트워크를 설계하는 대신, 모델 압축 기법은 학습된 모델을 수정하여 자원 요구량을 줄인다. 가지치기(Pruning), 양자화(Quantization), 지식 증류(Knowledge Distillation)는 유용한 학습 표현을 보존하면서 연산 또는 저장 공간의 부담을 줄일 수 있는 대표적인 방법이다.

가지치기(Pruning)는 예측 성능에 상대적으로 적은 영향을 미치는 가중치, 채널, 필터 또는 기타 네트워크 구성 요소를 제거한다. 비구조적 가지치기(Unstructured Pruning)는 개별 가중치를 제거하여 희소성(Sparsity)을 증가시키는 반면, 구조적 가지치기(Structured Pruning)는 더 큰 아키텍처 구성 요소를 제거한다. 구조적 가지치기는 기존 추론 엔진이 실행할 수 있는 더 작은 밀집 연산 구조(Dense Computational Structures)를 생성하므로 일반적인 하드웨어에서 더욱 실용적인 가속 효과를 제공하는 경우가 많다.

양자화(Quantization)는 신경망의 가중치와 활성화를 표현하는 데 사용되는 수치 정밀도(Numerical Precision)를 낮추는 기술이다. 기존 CNN 구현은 일반적으로 32비트 부동소수점(32-bit Floating-Point) 값을 사용하는 반면, 최적화된 추론 시스템은 FP16 또는 INT8 표현을 사용할 수 있다. 정밀도를 낮추면 메모리 사용량을 줄이고 연산 처리량을 향상하며 에너지 요구량을 낮출 수 있다. 다만 이러한 효과는 대상 하드웨어가 해당 연산 가속 기능을 적절하게 지원할 때 더욱 크게 나타난다.

지식 증류(Knowledge Distillation)는 더 큰 교사 네트워크(Teacher Network)에서 더 작은 학생 네트워크(Student Network)로 정보를 전달하는 방법이다. 학생 네트워크는 정답 레이블(Ground-Truth Labels)만을 학습하는 대신, 교사 네트워크의 출력 분포(Output Distributions) 또는 중간 표현(Intermediate Representations)에서도 학습할 수 있다. 이러한 접근 방식은 경량 CNN이 더 큰 아키텍처의 전체 연산 구조를 복제하지 않으면서도 유용한 의미론적 지식(Semantic Knowledge)을 유지하도록 도와 예측 성능을 향상할 수 있다.

하드웨어 인식 최적화(Hardware-Aware Optimization)는 CNN의 효율성이 신경망 아키텍처와 대상 컴퓨팅 플랫폼 사이의 상호작용에 따라 달라진다는 점을 고려한다. CPU, GPU, 신경망 처리 장치(Neural Processing Units, NPUs), 전용 AI 가속기(Dedicated AI Accelerators)는 서로 다른 실행 패턴과 수치 형식을 지원한다. 한 플랫폼에서 효율적으로 작동하는 아키텍처가 다른 플랫폼에서는 낮은 성능을 보일 수 있다. 따라서 모델을 선택할 때는 실제 하드웨어 특성과 배포 요구사항을 함께 고려해야 한다.

배포 프레임워크(Deployment Frameworks)와 추론 최적화 엔진(Inference Optimization Engines)은 학습된 CNN을 하드웨어 호환 실행 형식으로 변환하는 기능을 제공한다. ONNX는 다양한 프레임워크 간의 모델 표현과 상호 운용성(Interoperability)을 지원하며, TensorRT는 호환되는 NVIDIA 하드웨어에서 신경망 추론을 최적화한다. 그래프 최적화(Graph Optimization), 연산자 융합(Operator Fusion), 정밀도 변환(Precision Conversion), 커널 선택(Kernel Selection)은 전체 아키텍처를 다시 설계하지 않고도 실행 성능을 향상할 수 있다.

효율적인 CNN 개발에는 기존의 정확도 측정 범위를 넘어서는 종합적인 평가 방법론(Comprehensive Evaluation Methodology)이 필요하다. 분류 정확도(Classification Accuracy), 탐지 평균 정밀도(Detection Mean Average Precision), 분할 평가 지표(Segmentation Metrics)와 함께 추론 지연 시간, 처리량, 최대 메모리 사용량(Peak Memory Usage), 모델 크기, 전력 소비, 열적 안정성(Thermal Stability)을 고려해야 한다. 이러한 측정값은 실제 배포 환경에서 모델이 예측 성능과 운영 요구사항을 모두 충족하는지 보여준다.

정확도와 연산 효율성의 관계는 일반적으로 정확도-효율성 절충(Accuracy-Efficiency Trade-off)으로 설명된다. 모델 용량(Model Capacity)을 증가시키면 인식 성능이 향상될 수 있지만, 동시에 자원 소비도 증가한다. 반대로 과도한 압축은 필수적인 표현 능력을 제거할 수 있다. 따라서 목표는 반드시 가장 작은 CNN을 만드는 것이 아니라, 정의된 자원 제약 내에서 충분한 예측 신뢰성을 확보하는 아키텍처를 찾는 것이다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 효율적인 CNN은 제조 제품의 연속 검사, 결함 탐지, 치수 분석, 자동 분류를 가능하게 한다. 생산 라인은 대상 물체가 다음 처리 단계에 도달하기 전에 예측 결과를 생성해야 하는 경우가 많다. 경량 모델은 인프라 비용을 줄이면서 고속 검사를 지원할 수 있다. 그러나 최적화 과정에서도 작은 결함이나 운영상 중요한 시각적 특성에 대한 민감도는 유지되어야 한다.

로보틱스와 물리적 AI(Physical AI)에서 효율적인 CNN은 지각-행동 루프(Perception-Action Loop)에 직접적으로 기여한다. 로봇은 위치 추정(Localization), 지도 작성(Mapping), 센서 융합(Sensor Fusion), 동작 계획(Motion Planning), 제어(Control)를 동시에 수행하면서 시각적 관측 정보를 해석해야 한다. 연산 비용이 지나치게 높은 지각 모델은 이러한 추가 기능에 필요한 컴퓨팅 자원을 소모할 수 있다. 효율적인 CNN은 반응성 있는 자율 동작을 지원하면서 사용 가능한 연산 자원을 여러 기능에 분배할 수 있도록 한다.

효율적인 로컬 추론(Local Inference)은 시스템 자율성과 데이터 개인정보 보호(Data Privacy)를 향상할 수도 있다. 엣지 장치에서 직접 이미지를 처리하면 민감한 시각 정보를 외부 서버로 전송할 필요성을 줄일 수 있다. 필요한 모델과 컴퓨팅 자원이 로컬에 유지된다면 네트워크 연결이 중단된 상황에서도 필수적인 지각 작업을 계속 수행할 수 있다. 다만 로컬 처리 환경에서도 적절한 보안 및 데이터 거버넌스(Data Governance) 체계가 뒷받침되어야 한다.

시스템 수준(System Level)에서 효율적인 CNN은 인공지능 배포와 관련된 총소유비용(Total Cost of Ownership)을 줄일 수 있다. 낮은 연산 요구량은 더 저렴한 하드웨어, 전력 소비 감소, 단순화된 냉각 시스템, 통신 인프라 비용 절감으로 이어질 수 있다. 이러한 이점은 장기간 지속적으로 작동하는 수백 또는 수천 개의 분산 장치에 시각 지능을 배포해야 하는 환경에서 더욱 중요해진다.

궁극적으로 효율적인 CNN은 정확도 중심의 신경망 개발에서 자원 인식형 AI 엔지니어링(Resource-Aware AI Engineering)으로의 전환을 의미한다. 효율적인 CNN이 중요한 이유는 시각적 인식 능력을 신뢰할 수 있고 확장 가능하며 경제적으로 지속 가능한 시스템으로 전환해야 하기 때문이다. 모델 복잡도(Model Complexity), 깊이별 분리 합성곱, 가지치기, 양자화, 추론 최적화, 엣지 배포(Edge Deployment)에 대한 이해는 실제 환경에서 CNN을 구현하기 위한 핵심적인 기반을 제공한다.

## 13.01 Model Size FLOPs Params Latency [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

Model size is one of the fundamental characteristics used to evaluate the efficiency of a Convolutional Neural Network (CNN). It describes the amount of storage required to represent a trained model and is commonly associated with the number of learnable parameters, the numerical precision of model weights, and the memory required during execution. A smaller model is generally easier to distribute and deploy on resource-constrained devices, but reduced storage requirements do not automatically guarantee faster inference or equivalent predictive accuracy.

The number of parameters (Parameters) represents the learnable weights and biases contained in a neural network. Convolutional layers, fully connected layers, normalization layers, and other trainable components contribute to the total parameter count. For a conventional convolutional layer, the number of parameters depends on the kernel dimensions, the number of input channels, the number of output channels, and whether bias terms are included.

For a convolutional layer with a kernel of size \\\\(K_h \\times K_w\\\\), \\\\(C\\_{in}\\\\) input channels, and \\\\(C\\_{out}\\\\) output channels, the parameter count can be calculated as \\\\(K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\). If each output channel has an independent bias term, the total becomes \\\\(K_h \\times K_w \\times C\\_{in} \\times C\\_{out}+C\\_{out}\\\\). This formula provides a straightforward way to estimate the storage requirements of conventional convolutional operations.

For example, a convolutional layer using a 3 × 3 kernel, 64 input channels, and 128 output channels contains \\\\(3 \\times 3 \\times 64 \\times 128=73,728\\\\) weight parameters. When bias terms are enabled, another 128 parameters are added, resulting in 73,856 parameters. Increasing the number of channels can substantially increase parameter counts because the number of weights depends on the product of the input and output channel dimensions.

Fully connected layers often contain considerably more parameters than individual convolutional layers. A fully connected layer connecting 4,096 input features to 1,000 output units requires \\\\(4,096 \\times 1,000=4,096,000\\\\) weights, excluding biases. This characteristic explains why traditional CNN architectures with large fully connected classification heads can have substantial model sizes. Global average pooling and compact classification heads are commonly used to reduce this overhead.

The parameter count alone does not completely determine the actual model storage size. The numerical precision used to represent each parameter is equally important. A model containing 10 million parameters requires approximately 40 MB when weights are stored using FP32, which allocates 4 bytes per parameter. The same model requires approximately 20 MB with FP16 or 10 MB with INT8 representation, assuming all parameters use the corresponding precision.

The relationship between parameter count and model size can be expressed as Model Size = Number of Parameters × Bytes per Parameter. This calculation provides a useful theoretical estimate of the storage required for model weights. However, actual model files may also contain metadata, normalization information, architecture configurations, quantization parameters, and other implementation-specific information. Consequently, the file size observed after model export may differ from the theoretical weight-storage estimate.

Floating-point operations (FLOPs) provide another important measurement for evaluating CNN computational complexity. FLOPs estimate the number of arithmetic operations required to execute a model for a given input shape. Unlike parameter count, which primarily describes the quantity of learned weights, FLOPs describe the computational workload associated with using those weights. This distinction is important because a model with relatively few parameters can still require substantial computation.

A conventional convolutional layer performs repeated multiply-and-accumulate operations across spatial locations, input channels, and output channels. For an output feature map with dimensions \\\\(H\\_{out} \\times W\\_{out}\\\\), its computational workload is approximately \\\\(H\\_{out} \\times W\\_{out} \\times K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\) multiply-accumulate operations. This estimate assumes standard dense convolution and excludes additional operations such as activation functions and normalization.

A multiply-accumulate operation (MAC) combines multiplication and addition into one computational unit. In many CNN profiling conventions, one MAC is counted as two floating-point operations because it contains one multiplication and one addition. Therefore, FLOPs are frequently estimated as approximately twice the MAC count. However, different profiling tools and research papers sometimes use FLOPs and MACs with different counting conventions. Meaningful comparisons require understanding the convention used by each measurement source.

Input resolution has a significant influence on computational complexity. When an image passes through a convolutional network, the spatial dimensions of intermediate feature maps determine how frequently convolutional kernels are applied. Increasing the input resolution generally increases the number of spatial operations, even when the network architecture and parameter count remain unchanged. For example, doubling both image dimensions can increase the computational workload of many convolutional layers by approximately four times.

Network depth and channel width also influence FLOPs. Increasing network depth introduces additional computational blocks, while increasing channel width expands the number of operations within convolutional layers. Since conventional convolution depends on both input and output channel counts, increasing channel dimensions can produce a substantial increase in computational cost. Efficient CNN architectures therefore carefully balance depth, width, and spatial resolution to maintain useful representation capacity.

The distinction between parameter count and FLOPs becomes particularly important when comparing different CNN architectures. A network with shared convolutional weights may have relatively few parameters but apply those weights across many spatial locations. As a result, it can require substantial computation despite its compact storage size. Conversely, a network containing large fully connected layers may have many parameters while performing comparatively fewer operations than expected during certain inference workloads.

Latency represents the time required for a neural network to process an input and produce its output. It is commonly measured in milliseconds (ms) and provides a direct indication of how quickly a model responds to an individual inference request. Unlike parameter count and FLOPs, which are primarily architecture-related estimates, latency depends strongly on the actual hardware, software environment, numerical precision, memory behavior, and execution configuration.

Model inference latency should be distinguished from end-to-end system latency. In a computer vision application, the complete processing pipeline may include image acquisition, data transfer, preprocessing, neural network inference, postprocessing, communication, and output delivery. The total latency can be expressed as the sum of these processing stages. In robotic systems, additional delays may arise from sensor synchronization, decision-making, control computation, and actuator response.

Average latency is frequently used when reporting inference performance, but it does not fully describe real-time behavior. A model may achieve a low average latency while occasionally producing significantly delayed results. For applications involving autonomous navigation, industrial inspection, or robotic manipulation, these variations can affect operational reliability. Therefore, latency distributions and percentile measurements are often more informative than average latency alone.

The 50th percentile latency (P50) represents the median processing time, meaning that half of the measured inference requests complete within this time. The 95th percentile (P95) indicates the latency below which 95 percent of requests are completed, while P99 represents the corresponding threshold for 99 percent of requests. These measurements help identify occasional delays and execution instability that may not be visible when examining average latency alone.

Throughput and latency are related but different performance measurements. Throughput describes how many inference operations can be completed within a specific period, commonly expressed as images per second (FPS) or inferences per second. Latency describes the time associated with processing an individual request. A system may achieve high throughput through batching and parallel execution while introducing additional waiting time for individual inputs.

Batch size influences both latency and throughput. Processing multiple images in a single batch can improve hardware utilization by allowing GPUs to execute larger parallel workloads. However, larger batches require additional memory and may increase the time an individual image waits before its result becomes available. For real-time edge applications, batch size must therefore be selected according to response-time requirements rather than maximizing throughput alone.

The theoretical relationship between latency and throughput is sometimes approximated using FPS = 1000 / Latency(ms), assuming sequential processing with one image per inference operation and no additional pipeline effects. For example, an inference latency of 20 ms corresponds to approximately 50 images per second under these assumptions. In practice, asynchronous execution, batching, overlapping operations, and multiple processing stages can cause measured throughput to differ from this simple calculation.

Hardware characteristics strongly influence the relationship between FLOPs and actual latency. A GPU may provide substantial theoretical computational capacity, but the model must expose sufficient parallelism to utilize that capacity effectively. Small convolutional operations, irregular tensor dimensions, memory transfers, and unsupported operators can prevent efficient execution. Consequently, two networks with similar FLOP counts may exhibit considerably different inference times on the same hardware.

Memory access patterns are another important determinant of inference performance. CNN execution involves repeatedly loading weights, accessing intermediate feature maps, and writing computed activations. If memory bandwidth becomes the primary bottleneck, increasing theoretical arithmetic performance may provide little improvement. Efficient architectures must therefore consider memory locality, tensor layout, cache behavior, and the amount of intermediate data generated during execution.

Activation memory must be distinguished from parameter storage. Parameters represent the learned values stored in the model, whereas activations are intermediate tensors generated during forward propagation. Their memory requirements depend on input resolution, batch size, feature map dimensions, channel counts, and execution strategy. A compact model with relatively few parameters can still require substantial runtime memory when processing high-resolution images or large batches.

The total memory requirement of an edge inference system extends beyond the model weights and activation tensors. Image buffers, sensor data, preprocessing operations, postprocessing structures, runtime libraries, operating system services, and application processes also consume memory. In multi-camera robotic systems, several image streams may remain active simultaneously. Therefore, model memory estimates should be evaluated within the complete application environment rather than in isolation.

Numerical precision affects computational performance as well as storage requirements. FP32 provides relatively high numerical precision and is commonly used during model training and reference evaluation. FP16 reduces the representation size and can accelerate inference on hardware with optimized half-precision execution units. INT8 quantization reduces numerical precision further and can provide substantial performance improvements on compatible inference accelerators.

However, lower numerical precision does not guarantee proportional performance improvement. Hardware support, operator compatibility, quantization overhead, memory alignment, and kernel implementation determine the actual benefit. Quantization can also introduce numerical errors that affect prediction quality. Therefore, FP16 and INT8 models should be evaluated using both performance measurements and task-specific accuracy metrics before deployment.

Practical CNN profiling requires a consistent measurement environment. The model should be evaluated using a fixed input resolution, batch size, execution precision, hardware configuration, and software runtime. Initial executions may include model initialization, memory allocation, kernel compilation, or other preparation activities. These operations should be separated from steady-state inference measurements to avoid misleading latency estimates.

In PyTorch, model complexity can be examined through parameter counting, computational profiling, and runtime measurement. The total number of parameters can be obtained by summing the number of elements in trainable model tensors. Computational analysis tools can estimate FLOPs or MACs for a specified input shape, while CUDA events or suitable profiling utilities can measure actual GPU execution time. Synchronization is important because GPU operations are frequently executed asynchronously.

A reliable benchmarking procedure should include warm-up iterations followed by repeated inference measurements. Warm-up allows the runtime to initialize execution resources and establish stable operating conditions. Measurements should include average latency and relevant percentile values, while throughput should be measured independently under the intended execution configuration. Repeating tests helps identify variability caused by hardware scheduling, memory behavior, and background processes.

The distinction between theoretical and measured performance is particularly important when deploying models on NVIDIA Jetson platforms and other embedded computing devices. Advertised GPU performance or TOPS values describe theoretical hardware capabilities under specific conditions. They do not indicate how quickly a particular CNN will execute. Actual performance depends on architecture, precision, memory bandwidth, thermal conditions, software optimization, and hardware utilization.

For example, a CNN with 5 million parameters and 2 GFLOPs may appear suitable for an embedded platform based on its compact size and low theoretical computational complexity. However, its actual suitability cannot be established without measuring inference latency, memory consumption, and sustained throughput on the target device. A different architecture with a slightly larger parameter count may execute faster because it uses hardware-supported operators and more efficient memory access patterns.

Input resolution must also be distinguished from sensor resolution. An industrial camera may capture images at 2592 × 1944 pixels, while the CNN processes resized inputs at 640 × 640 pixels. The sensor resolution determines the original visual information available to the system, whereas model input resolution determines the spatial dimensions used during neural network inference. Resizing operations introduce additional processing costs and may affect the detection of small visual features.

In multi-camera applications, workload estimation must consider the number of input streams and their operating frame rates. If a system processes several cameras simultaneously, the total inference demand depends on the number of streams, the inference frequency assigned to each stream, and the processing time per inference. The computational budget should also account for other neural networks operating on the same device, including object detection, classification, tracking, and depth estimation.

A practical edge computing design should avoid allocating the entire available hardware capacity to neural network inference. Sensor processing, communication, control, system monitoring, and unexpected computational workloads require additional resources. Maintaining an operational reserve helps prevent resource contention and supports predictable execution under changing environmental conditions. An engineering target of approximately 80 percent maximum sustained resource utilization, with 20 percent reserved capacity, can provide a useful initial planning guideline.

Thermal behavior must be included in sustained performance evaluation. A model may achieve excellent latency during a short benchmark but exhibit slower execution after extended operation because of increasing device temperature and thermal throttling. Edge devices installed inside industrial enclosures or mobile robots may experience restricted cooling and changing environmental temperatures. Consequently, performance measurements should include sustained workloads under representative operating conditions.

Model selection should ultimately be based on a multi-dimensional comparison rather than a single efficiency metric. Parameter count describes model storage complexity, FLOPs estimate computational workload, latency measures response time, and throughput describes processing capacity. Peak memory usage, energy consumption, thermal stability, and predictive accuracy provide additional information required to determine deployment suitability.

For Physical AI systems, these measurements should be interpreted in relation to the complete perception and control architecture. An edge device may execute multiple CNN models while simultaneously processing camera streams, lidar observations, localization information, and navigation commands. The most appropriate model is therefore not necessarily the one with the lowest FLOPs or smallest parameter count, but the one that satisfies perception accuracy, timing, memory, and resource constraints within the available computing platform.

Understanding model size, FLOPs, parameters, and latency establishes a quantitative foundation for efficient CNN engineering. These measurements connect neural network architecture with actual hardware behavior and provide a reproducible basis for comparing candidate models. When combined with target-device profiling and sustained system-level evaluation, they enable engineers to select CNN architectures that deliver reliable visual intelligence under practical computational constraints.

모델 크기(Model Size)는 합성곱 신경망(Convolutional Neural Network, CNN)의 효율성을 평가하는 데 사용되는 기본적인 특성 중 하나이다. 모델 크기는 학습된 모델을 표현하는 데 필요한 저장 공간의 크기를 의미하며, 일반적으로 학습 가능한 파라미터(Parameter)의 수, 모델 가중치(Model Weights)의 수치 정밀도(Numerical Precision), 실행 중 필요한 메모리와 관련된다. 작은 모델은 일반적으로 자원 제약형 장치(Resource-Constrained Devices)에 배포하고 배포 파일을 관리하기 쉽지만, 저장 공간 요구량이 작다고 해서 반드시 추론 속도가 빠르거나 예측 정확도가 동일하게 유지되는 것은 아니다.

파라미터 수(Parameter Count)는 신경망에 포함된 학습 가능한 가중치(Weights)와 편향(Biases)의 개수를 나타낸다. 합성곱 계층(Convolutional Layers), 완전연결 계층(Fully Connected Layers), 정규화 계층(Normalization Layers) 및 기타 학습 가능한 구성 요소가 전체 파라미터 수에 기여한다. 일반적인 합성곱 계층의 파라미터 수는 커널 크기(Kernel Dimensions), 입력 채널(Input Channels) 수, 출력 채널(Output Channels) 수, 편향 항의 포함 여부에 따라 결정된다.

커널 크기가 \\\\(K_h \\times K_w\\\\)이고, \\\\(C\\_{in}\\\\)개의 입력 채널과 \\\\(C\\_{out}\\\\)개의 출력 채널을 갖는 합성곱 계층의 파라미터 수는 \\\\(K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\)으로 계산할 수 있다. 각 출력 채널에 독립적인 편향 항이 포함된다면 전체 파라미터 수는 \\\\(K_h \\times K_w \\times C\\_{in} \\times C\\_{out}+C\\_{out}\\\\)이 된다. 이 공식은 일반적인 합성곱 연산의 저장 공간 요구량을 추정하는 간단하고 효과적인 방법을 제공한다.

예를 들어, 3 × 3 커널, 64개의 입력 채널, 128개의 출력 채널을 사용하는 합성곱 계층은 \\\\(3 \\times 3 \\times 64 \\times 128=73,728\\\\)개의 가중치 파라미터를 포함한다. 편향 항이 활성화되어 있다면 128개의 파라미터가 추가되어 총 73,856개가 된다. 채널 수를 증가시키면 가중치 수가 입력 채널과 출력 채널 차원의 곱에 따라 결정되므로 파라미터 수가 상당히 증가할 수 있다.

완전연결 계층(Fully Connected Layers)은 개별 합성곱 계층보다 훨씬 많은 파라미터를 포함하는 경우가 많다. 4,096개의 입력 특징과 1,000개의 출력 유닛을 연결하는 완전연결 계층은 편향을 제외하고도 \\\\(4,096 \\times 1,000=4,096,000\\\\)개의 가중치를 필요로 한다. 이러한 특성은 대규모 완전연결 분류 헤드(Fully Connected Classification Head)를 사용하는 전통적인 CNN 아키텍처의 모델 크기가 상당히 커질 수 있는 이유를 설명한다. 전역 평균 풀링(Global Average Pooling)과 소형 분류 헤드(Compact Classification Heads)는 이러한 부담을 줄이기 위해 일반적으로 사용된다.

파라미터 수만으로 실제 모델 저장 크기(Model Storage Size)가 완전히 결정되는 것은 아니다. 각 파라미터를 표현하는 데 사용되는 수치 정밀도도 동일하게 중요하다. 1,000만 개의 파라미터를 포함하는 모델은 가중치를 FP32로 저장할 경우 약 40MB가 필요하다. FP32는 파라미터당 4바이트를 할당하기 때문이다. 동일한 모델은 FP16을 사용하면 약 20MB, INT8 표현을 사용하면 약 10MB가 필요하다. 이는 모든 파라미터가 해당 정밀도 형식으로 저장된다고 가정한 것이다.

파라미터 수와 모델 크기의 관계는 모델 크기(Model Size) = 파라미터 수(Number of Parameters) × 파라미터당 바이트 수(Bytes per Parameter)로 표현할 수 있다. 이 계산은 모델 가중치 저장에 필요한 이론적인 공간을 추정하는 데 유용하다. 그러나 실제 모델 파일에는 메타데이터(Metadata), 정규화 정보(Normalization Information), 아키텍처 설정(Architecture Configurations), 양자화 파라미터(Quantization Parameters) 및 기타 구현별 정보가 포함될 수 있다. 따라서 모델을 내보낸 후 관찰되는 실제 파일 크기는 이론적인 가중치 저장 공간 추정치와 다를 수 있다.

부동소수점 연산(Floating-Point Operations, FLOPs)은 CNN의 연산 복잡도(Computational Complexity)를 평가하기 위한 또 다른 중요한 측정 지표이다. FLOPs는 특정 입력 형태(Input Shape)에 대해 모델을 실행하는 데 필요한 산술 연산의 수를 추정한다. 학습된 가중치의 양을 주로 설명하는 파라미터 수와 달리, FLOPs는 해당 가중치를 사용하는 과정에서 발생하는 연산량을 설명한다. 이러한 차이는 파라미터가 비교적 적은 모델이라도 상당한 연산을 요구할 수 있다는 점에서 중요하다.

일반적인 합성곱 계층은 공간적 위치(Spatial Locations), 입력 채널, 출력 채널에 걸쳐 반복적인 곱셈 누산 연산(Multiply-and-Accumulate Operations)을 수행한다. 출력 특징 맵(Output Feature Map)의 크기가 \\\\(H\\_{out} \\times W\\_{out}\\\\)일 때, 해당 계층의 연산량은 대략 \\\\(H\\_{out} \\times W\\_{out} \\times K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\)개의 곱셈 누산 연산으로 추정할 수 있다. 이 추정치는 표준 밀집 합성곱(Dense Convolution)을 가정하며, 활성화 함수(Activation Functions)와 정규화 연산(Normalization Operations) 등은 제외한다.

곱셈 누산 연산(Multiply-Accumulate Operation, MAC)은 곱셈과 덧셈을 하나의 연산 단위로 결합한 것이다. 많은 CNN 프로파일링 관례에서는 하나의 MAC에 곱셈 한 번과 덧셈 한 번이 포함되므로 두 개의 부동소수점 연산으로 계산한다. 따라서 FLOPs는 일반적으로 MAC 수의 약 두 배로 추정된다. 그러나 프로파일링 도구와 연구 논문에 따라 FLOPs와 MACs의 계산 기준이 서로 다를 수 있다. 의미 있는 성능 비교를 위해서는 각 측정 자료에서 사용하는 계산 기준을 이해해야 한다.

입력 해상도(Input Resolution)는 연산 복잡도에 상당한 영향을 미친다. 이미지가 합성곱 네트워크를 통과할 때 중간 특징 맵의 공간적 차원은 합성곱 커널이 적용되는 횟수를 결정한다. 입력 해상도를 높이면 네트워크 아키텍처와 파라미터 수가 동일하더라도 일반적으로 공간 연산량이 증가한다. 예를 들어 이미지의 가로와 세로 크기를 각각 두 배로 늘리면 많은 합성곱 계층에서 연산량이 약 네 배 증가할 수 있다.

네트워크 깊이(Network Depth)와 채널 너비(Channel Width)도 FLOPs에 영향을 미친다. 네트워크 깊이를 증가시키면 추가적인 연산 블록이 도입되고, 채널 너비를 증가시키면 합성곱 계층 내부의 연산량이 확대된다. 일반적인 합성곱 연산은 입력 채널과 출력 채널 수 모두에 의존하므로 채널 차원을 증가시키면 연산 비용이 상당히 커질 수 있다. 따라서 효율적인 CNN 아키텍처는 유용한 표현 능력을 유지하면서 깊이, 너비, 공간 해상도의 균형을 신중하게 조정한다.

서로 다른 CNN 아키텍처를 비교할 때 파라미터 수와 FLOPs의 차이를 이해하는 것은 특히 중요하다. 가중치를 공유하는 네트워크는 파라미터 수가 비교적 적을 수 있지만, 동일한 가중치를 많은 공간적 위치에 적용한다. 그 결과 모델의 저장 크기는 작더라도 상당한 연산이 필요할 수 있다. 반대로 대규모 완전연결 계층을 포함하는 네트워크는 파라미터가 많지만, 특정 추론 작업에서는 예상보다 상대적으로 적은 연산을 수행할 수도 있다.

지연 시간(Latency)은 신경망이 입력 데이터를 처리하고 출력 결과를 생성하는 데 필요한 시간을 의미한다. 일반적으로 밀리초(ms) 단위로 측정하며, 모델이 개별 추론 요청에 얼마나 빠르게 응답하는지를 직접적으로 나타낸다. 파라미터 수와 FLOPs가 주로 아키텍처와 관련된 추정치인 것과 달리, 지연 시간은 실제 하드웨어, 소프트웨어 환경, 수치 정밀도, 메모리 동작, 실행 설정에 크게 의존한다.

모델 추론 지연 시간(Model Inference Latency)은 종단 간 시스템 지연 시간(End-to-End System Latency)과 구분해야 한다. 컴퓨터 비전 응용 시스템의 전체 처리 파이프라인에는 이미지 획득(Image Acquisition), 데이터 전송(Data Transfer), 전처리(Preprocessing), 신경망 추론, 후처리(Postprocessing), 통신(Communication), 출력 전달(Output Delivery)이 포함될 수 있다. 로봇 시스템에서는 센서 동기화(Sensor Synchronization), 의사결정(Decision-Making), 제어 연산(Control Computation), 액추에이터 응답(Actuator Response) 과정에서도 추가적인 지연이 발생할 수 있다.

평균 지연 시간(Average Latency)은 추론 성능을 보고할 때 자주 사용되지만, 실시간 동작 특성을 완전히 설명하지는 못한다. 모델이 평균적으로 낮은 지연 시간을 달성하더라도 특정 상황에서는 상당히 늦은 결과를 생성할 수 있다. 자율 주행, 산업 검사, 로봇 조작과 관련된 응용에서는 이러한 변동이 운영 신뢰성에 영향을 미칠 수 있다. 따라서 평균 지연 시간만 확인하는 것보다 지연 시간 분포(Latency Distribution)와 백분위수 측정(Percentile Measurements)을 함께 확인하는 것이 더 유용하다.

50번째 백분위 지연 시간(P50)은 측정된 추론 요청 중 절반이 이 시간 이내에 완료되는 중앙값 처리 시간을 나타낸다. 95번째 백분위수(P95)는 전체 요청의 95%가 완료되는 지연 시간 기준을 의미하며, P99는 99%에 해당하는 기준이다. 이러한 측정값은 평균 지연 시간만으로는 확인하기 어려운 일시적인 지연과 실행 불안정성을 파악하는 데 도움을 준다.

처리량(Throughput)과 지연 시간은 서로 관련되어 있지만 다른 성능 측정 지표이다. 처리량은 특정 시간 동안 완료할 수 있는 추론 작업의 수를 의미하며, 일반적으로 초당 이미지 수(Images per Second, FPS) 또는 초당 추론 횟수(Inferences per Second)로 표현한다. 지연 시간은 개별 요청을 처리하는 데 걸리는 시간을 나타낸다. 시스템은 배치 처리(Batching)와 병렬 실행(Parallel Execution)을 통해 높은 처리량을 달성할 수 있지만, 개별 입력의 결과가 생성되기까지 대기 시간이 증가할 수도 있다.

배치 크기(Batch Size)는 지연 시간과 처리량 모두에 영향을 미친다. 여러 이미지를 하나의 배치로 처리하면 GPU가 더 큰 병렬 작업을 수행하여 하드웨어 활용률(Hardware Utilization)을 향상할 수 있다. 그러나 배치가 커지면 추가 메모리가 필요하고, 개별 이미지가 결과를 받기 전에 대기하는 시간이 증가할 수 있다. 따라서 실시간 엣지 응용에서는 처리량을 무조건 최대화하기보다 응답 시간 요구사항에 따라 배치 크기를 결정해야 한다.

지연 시간과 처리량의 이론적인 관계는 순차 실행, 이미지당 하나의 추론 연산, 추가적인 파이프라인 효과가 없다는 가정하에 FPS = 1000 / Latency(ms)로 근사할 수 있다. 예를 들어 추론 지연 시간이 20ms라면 이러한 가정에서 초당 약 50개의 이미지를 처리할 수 있다. 실제로는 비동기 실행(Asynchronous Execution), 배치 처리, 연산 중첩(Overlapping Operations), 다중 처리 단계로 인해 측정된 처리량이 이 단순한 계산과 다를 수 있다.

하드웨어 특성은 FLOPs와 실제 지연 시간 사이의 관계에 큰 영향을 미친다. GPU가 높은 이론적 연산 성능을 제공하더라도 모델이 해당 연산 성능을 충분히 활용할 수 있는 병렬성을 제공해야 한다. 작은 합성곱 연산, 불규칙한 텐서 차원, 메모리 전송, 지원되지 않는 연산자는 효율적인 실행을 방해할 수 있다. 따라서 FLOPs 수가 비슷한 두 네트워크라도 동일한 하드웨어에서 상당히 다른 추론 시간을 보일 수 있다.

메모리 접근 패턴(Memory Access Patterns)은 추론 성능을 결정하는 또 다른 중요한 요소이다. CNN 실행 과정에서는 가중치를 반복적으로 불러오고, 중간 특징 맵에 접근하며, 계산된 활성화 값을 기록한다. 메모리 대역폭이 주요 병목 현상이 되면 이론적인 산술 연산 성능을 높이더라도 성능이 거의 개선되지 않을 수 있다. 따라서 효율적인 아키텍처는 메모리 지역성(Memory Locality), 텐서 레이아웃(Tensor Layout), 캐시 동작(Cache Behavior), 중간 데이터 생성량을 함께 고려해야 한다.

활성화 메모리(Activation Memory)는 파라미터 저장 공간(Parameter Storage)과 구분해야 한다. 파라미터는 학습된 값을 의미하지만, 활성화는 순전파(Forward Propagation) 과정에서 생성되는 중간 텐서를 의미한다. 활성화 메모리 요구량은 입력 해상도, 배치 크기, 특징 맵 크기, 채널 수, 실행 전략에 따라 달라진다. 따라서 파라미터가 비교적 적은 소형 모델이라도 고해상도 이미지를 처리하거나 대규모 배치를 사용하는 경우 상당한 실행 메모리가 필요할 수 있다.

엣지 추론 시스템의 전체 메모리 요구량은 모델 가중치와 활성화 텐서에만 국한되지 않는다. 이미지 버퍼(Image Buffers), 센서 데이터, 전처리 연산, 후처리 구조, 런타임 라이브러리(Runtime Libraries), 운영체제 서비스, 응용 프로그램 프로세스도 메모리를 소비한다. 다중 카메라 로봇 시스템에서는 여러 이미지 스트림이 동시에 활성화되어 있을 수 있다. 따라서 모델 메모리 요구량은 독립적으로 평가하기보다 전체 응용 환경에서 검토해야 한다.

수치 정밀도(Numerical Precision)는 저장 요구량뿐만 아니라 연산 성능에도 영향을 미친다. FP32는 비교적 높은 수치 정밀도를 제공하며 모델 학습과 기준 성능 평가에 일반적으로 사용된다. FP16은 표현 크기를 줄이고 최적화된 반정밀도 연산 장치(Half-Precision Execution Units)를 지원하는 하드웨어에서 추론을 가속할 수 있다. INT8 양자화(INT8 Quantization)는 수치 정밀도를 더욱 낮추며, 호환되는 추론 가속기에서 상당한 성능 향상을 제공할 수 있다.

그러나 수치 정밀도를 낮춘다고 해서 성능이 비례하여 향상되는 것은 아니다. 하드웨어 지원, 연산자 호환성(Operator Compatibility), 양자화 오버헤드(Quantization Overhead), 메모리 정렬(Memory Alignment), 커널 구현(Kernel Implementation)이 실제 이점을 결정한다. 또한 양자화는 예측 품질에 영향을 미치는 수치 오차를 발생시킬 수 있다. 따라서 FP16 및 INT8 모델은 배포 전에 성능 측정과 작업별 정확도 지표를 함께 사용하여 평가해야 한다.

실용적인 CNN 프로파일링(CNN Profiling)을 위해서는 일관된 측정 환경이 필요하다. 모델은 고정된 입력 해상도, 배치 크기, 실행 정밀도, 하드웨어 구성, 소프트웨어 런타임을 사용하여 평가해야 한다. 초기 실행에는 모델 초기화(Model Initialization), 메모리 할당(Memory Allocation), 커널 컴파일(Kernel Compilation) 및 기타 준비 작업이 포함될 수 있다. 이러한 작업은 안정적인 상태에서 수행되는 추론 측정과 분리하여 오해의 소지가 있는 지연 시간 측정을 방지해야 한다.

PyTorch에서는 파라미터 계산, 연산 프로파일링, 실행 시간 측정을 통해 모델 복잡도를 분석할 수 있다. 전체 파라미터 수는 학습 가능한 모델 텐서에 포함된 원소의 수를 합산하여 구할 수 있다. 연산 분석 도구는 지정된 입력 형태에 대한 FLOPs 또는 MACs를 추정할 수 있으며, CUDA 이벤트(CUDA Events)나 적절한 프로파일링 유틸리티를 사용하면 실제 GPU 실행 시간을 측정할 수 있다. GPU 연산은 비동기적으로 실행되는 경우가 많으므로 정확한 측정을 위해 동기화(Synchronization)가 중요하다.

신뢰할 수 있는 벤치마킹 절차(Benchmarking Procedure)에는 워밍업 반복(Warm-up Iterations)과 이후의 반복적인 추론 측정이 포함되어야 한다. 워밍업은 런타임이 실행 자원을 초기화하고 안정적인 작동 조건을 형성하도록 한다. 평균 지연 시간과 관련 백분위수 값을 측정해야 하며, 처리량은 실제 배포 환경에서 사용할 실행 설정을 기준으로 독립적으로 측정해야 한다. 반복적인 테스트는 하드웨어 스케줄링, 메모리 동작, 백그라운드 프로세스에 따른 변동을 파악하는 데 도움을 준다.

이론적 성능과 측정된 성능의 차이는 NVIDIA Jetson 플랫폼 및 기타 임베디드 컴퓨팅 장치에 모델을 배포할 때 특히 중요하다. 공개된 GPU 성능이나 TOPS 값은 특정 조건에서의 이론적인 하드웨어 성능을 설명한다. 이러한 수치만으로 특정 CNN이 얼마나 빠르게 실행될지는 알 수 없다. 실제 성능은 아키텍처, 수치 정밀도, 메모리 대역폭, 열적 조건, 소프트웨어 최적화, 하드웨어 활용률에 따라 달라진다.

예를 들어, 500만 개의 파라미터와 2 GFLOPs를 가진 CNN은 작은 모델 크기와 낮은 이론적 연산 복잡도를 기준으로 임베디드 플랫폼에 적합해 보일 수 있다. 그러나 대상 장치에서 추론 지연 시간, 메모리 소비, 지속적인 처리량을 측정하지 않고서는 실제 적합성을 확정할 수 없다. 파라미터 수가 조금 더 많은 다른 아키텍처라도 하드웨어가 지원하는 연산자와 더 효율적인 메모리 접근 패턴을 사용한다면 더 빠르게 실행될 수 있다.

입력 해상도(Input Resolution)는 센서 해상도(Sensor Resolution)와도 구분해야 한다. 산업용 카메라는 2592 × 1944 픽셀의 이미지를 촬영할 수 있지만, CNN은 이를 640 × 640 픽셀로 크기를 조정한 후 처리할 수 있다. 센서 해상도는 시스템에서 사용할 수 있는 원본 시각 정보의 양을 결정하고, 모델 입력 해상도는 신경망 추론에 사용되는 공간적 차원을 결정한다. 이미지 크기 조정(Resizing) 작업은 추가적인 처리 비용을 발생시키며 작은 시각적 특징의 탐지 성능에도 영향을 미칠 수 있다.

다중 카메라 응용에서는 입력 스트림의 수와 각 카메라의 작동 프레임 속도를 고려하여 작업량을 추정해야 한다. 시스템이 여러 카메라를 동시에 처리한다면 전체 추론 요구량은 스트림 수, 각 스트림에 할당된 추론 빈도, 추론당 처리 시간에 따라 결정된다. 객체 탐지(Object Detection), 분류(Classification), 추적(Tracking), 깊이 추정(Depth Estimation)을 포함하여 동일한 장치에서 작동하는 다른 신경망의 연산 요구량도 함께 고려해야 한다.

실용적인 엣지 컴퓨팅 설계에서는 사용 가능한 하드웨어 자원 전체를 신경망 추론에 할당하지 않아야 한다. 센서 처리, 통신, 제어, 시스템 모니터링, 예기치 않은 연산 작업에도 추가 자원이 필요하다. 운영 예비 용량(Operational Reserve)을 유지하면 자원 경합(Resource Contention)을 방지하고 변화하는 환경에서도 예측 가능한 실행을 지원할 수 있다. 지속적인 자원 활용률을 최대 약 80%로 설정하고 나머지 20%를 예비 용량으로 유지하는 방식은 초기 시스템 계획에 활용할 수 있는 실용적인 지침이다.

열적 동작(Thermal Behavior)은 지속적인 성능 평가에 반드시 포함되어야 한다. 모델은 짧은 벤치마크에서 우수한 지연 시간을 달성하더라도 장시간 작동한 후에는 장치 온도 상승과 열 스로틀링(Thermal Throttling)으로 인해 실행 속도가 느려질 수 있다. 산업용 인클로저 또는 이동형 로봇에 설치된 엣지 장치는 냉각이 제한되거나 주변 온도가 변화하는 환경에 놓일 수 있다. 따라서 실제 운영 조건을 반영한 환경에서 지속적인 부하를 적용하여 성능을 측정해야 한다.

모델 선택(Model Selection)은 단일 효율성 지표가 아니라 다차원적인 비교를 기반으로 이루어져야 한다. 파라미터 수는 모델 저장 복잡도를 설명하고, FLOPs는 연산 작업량을 추정하며, 지연 시간은 응답 시간을 측정하고, 처리량은 처리 용량을 나타낸다. 최대 메모리 사용량(Peak Memory Usage), 에너지 소비(Energy Consumption), 열적 안정성(Thermal Stability), 예측 정확도(Predictive Accuracy)는 배포 적합성을 판단하는 데 필요한 추가 정보를 제공한다.

물리적 AI(Physical AI) 시스템에서는 이러한 측정값을 전체 지각 및 제어 아키텍처(Perception and Control Architecture)와 관련지어 해석해야 한다. 엣지 장치는 카메라 스트림, 라이다(LiDAR) 관측 정보, 위치 추정(Localization) 정보, 내비게이션 명령을 동시에 처리하면서 여러 CNN 모델을 실행할 수 있다. 따라서 가장 적합한 모델이 반드시 FLOPs가 가장 낮거나 파라미터 수가 가장 적은 모델인 것은 아니다. 실제로는 사용 가능한 컴퓨팅 플랫폼 내에서 지각 정확도, 처리 시간, 메모리, 자원 제약을 충족하는 모델이 가장 적합하다.

모델 크기, FLOPs, 파라미터 수, 지연 시간에 대한 이해는 효율적인 CNN 엔지니어링을 위한 정량적 기반을 제공한다. 이러한 측정 지표는 신경망 아키텍처와 실제 하드웨어 동작을 연결하며, 후보 모델을 비교하기 위한 재현 가능한 기준을 제공한다. 대상 장치의 프로파일링과 지속적인 시스템 수준 평가를 결합하면 엔지니어는 실제 연산 제약 조건에서도 신뢰할 수 있는 시각 지능을 제공하는 CNN 아키텍처를 선택할 수 있다.

## 13.02 Depthwise Separable Convolution [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Depthwise separable convolution is an important architectural technique for reducing the computational complexity and parameter requirements of Convolutional Neural Networks (CNNs). Conventional convolution simultaneously performs spatial feature extraction and channel-wise feature combination. Although this operation is effective for learning complex visual representations, it can require substantial computation, particularly when feature maps contain many channels.

The central idea of depthwise separable convolution is to decompose a conventional convolution into two consecutive operations: depthwise convolution and pointwise convolution. Instead of learning spatial and channel relationships simultaneously, the architecture separates these responsibilities. This decomposition reduces redundant computations while retaining much of the representational capability required for visual recognition tasks.

In a conventional convolutional layer, every output channel is generated by applying filters across all input channels. Each filter contains spatial kernel weights for every input channel, and the resulting responses are combined to produce an output feature map. This operation allows the network to learn spatial patterns and cross-channel relationships simultaneously, but the number of required parameters and operations increases rapidly as channel dimensions grow.

Depthwise convolution changes this computational structure by applying an independent spatial convolution to each input channel. Each channel receives its own spatial filter, and the operation processes the spatial information without combining different channels. For example, when an input tensor contains 64 channels, a depthwise convolution normally applies 64 independent spatial filters, one to each channel.

The primary purpose of depthwise convolution is to extract spatial features efficiently. Each filter can learn patterns such as edges, textures, local gradients, and other spatial structures within its corresponding input channel. Because channels are processed independently, the operation avoids the repeated cross-channel combinations performed by conventional convolution. However, it also means that depthwise convolution alone cannot learn new relationships between different channels.

Pointwise convolution addresses this limitation by combining information across channels. It uses a 1 × 1 convolutional kernel to process the values at each spatial location. Although the kernel does not directly examine neighboring spatial positions, it combines information from all input channels to generate new output channels. This operation enables the network to learn channel-wise relationships and construct more expressive feature representations.

The combination of depthwise and pointwise convolution provides a computationally efficient alternative to conventional convolution. Depthwise convolution extracts spatial information independently within each channel, while pointwise convolution integrates the resulting information across channels. Together, these operations approximate the functional role of a conventional convolutional layer with substantially fewer parameters and multiply-accumulate operations under common configurations.

The mathematical difference between conventional and depthwise separable convolution can be described using the dimensions of the input and output feature maps. Let the input contain \\\\(C\\_{in}\\\\) channels, the output contain \\\\(C\\_{out}\\\\) channels, and the spatial kernel have dimensions \\\\(K_h \\times K_w\\\\). The output feature map has spatial dimensions \\\\(H\\_{out} \\times W\\_{out}\\\\), assuming the selected stride and padding configuration.

For a conventional convolution, the number of weight parameters is \\\\(K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\), excluding bias terms. Each output channel requires a separate spatial kernel for every input channel. Consequently, parameter requirements increase with both the input and output channel dimensions, making conventional convolution increasingly expensive in wider networks.

For depthwise convolution, the number of parameters is \\\\(K_h \\times K_w \\times C\\_{in}\\\\) when the depth multiplier is one. Each input channel has its own spatial kernel, and no cross-channel combination occurs during this stage. The subsequent pointwise convolution requires \\\\(C\\_{in} \\times C\\_{out}\\\\) parameters because its 1 × 1 kernels combine all input channels to produce the desired output channels.

Therefore, the total number of parameters in a depthwise separable convolution is \\\\(K_h \\times K_w \\times C\\_{in}+C\\_{in} \\times C\\_{out}\\\\), excluding bias terms. Compared with conventional convolution, the reduction can be substantial when the spatial kernel is larger than 1 × 1 and the number of channels is sufficiently large. This mathematical decomposition explains the efficiency advantages of depthwise separable convolution.

The computational cost follows a similar relationship. Conventional convolution requires approximately \\\\(H\\_{out} \\times W\\_{out} \\times K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\) multiply-accumulate operations (MACs). Depthwise separable convolution requires approximately \\\\(H\\_{out} \\times W\\_{out} \\times (K_h \\times K_w \\times C\\_{in}+C\\_{in} \\times C\\_{out})\\\\) MACs. These expressions exclude additional operations such as activation functions and normalization.

For a practical example, consider an input feature map with 64 channels and a 3 × 3 spatial kernel, producing 128 output channels. A conventional convolution requires \\\\(3 \\times 3 \\times 64 \\times 128=73,728\\\\) weight parameters. A depthwise separable implementation requires \\\\(3 \\times 3 \\times 64=576\\\\) depthwise parameters and \\\\(64 \\times 128=8,192\\\\) pointwise parameters, resulting in only 8,768 parameters.

In this example, depthwise separable convolution reduces the number of convolutional weights by approximately 88 percent compared with conventional convolution. Since both operations are applied at the same output spatial resolution, the reduction in MACs follows the same proportion under the stated assumptions. This demonstrates why depthwise separable convolution is particularly attractive for networks operating under strict computational and memory constraints.

The efficiency advantage becomes more significant as the number of output channels increases. Conventional convolution repeatedly applies spatial kernels across every input-output channel combination. Depthwise separable convolution performs spatial filtering only once per input channel and then uses inexpensive 1 × 1 operations for channel mixing. This structure reduces the duplication of spatial filtering operations across output channels.

The depth multiplier is another important concept in depthwise convolution. It determines how many independent spatial filters are applied to each input channel. With a depth multiplier of one, each input channel produces one output channel during the depthwise stage. A multiplier greater than one allows each input channel to generate multiple output channels, increasing the representational capacity of the spatial filtering operation.

When the depth multiplier is \\\\(m\\\\), the depthwise stage produces \\\\(m \\times C\\_{in}\\\\) channels. Its parameter count becomes \\\\(K_h \\times K_w \\times C\\_{in} \\times m\\\\). The subsequent pointwise convolution combines these expanded channels into the desired output dimension. Although a larger multiplier can improve feature diversity, it also increases computational cost and should be selected according to the application requirements.

Depthwise separable convolution also influences the design of neural network blocks. In practical architectures, depthwise and pointwise operations are frequently combined with batch normalization and nonlinear activation functions. These additional components help stabilize optimization and introduce nonlinear transformations into the feature extraction process. The resulting structure is commonly referred to as a depthwise separable convolution block.

The placement of activation functions within such blocks can influence representational behavior. A nonlinear activation following the depthwise operation allows spatially filtered responses to undergo nonlinear transformation before channel mixing. An additional activation after pointwise convolution further transforms the integrated representation. However, the exact arrangement depends on the architecture and its optimization objectives.

MobileNet is one of the most influential CNN architectures built around depthwise separable convolution. Its original design introduced this operation as a fundamental mechanism for reducing computation and model size. Instead of relying entirely on conventional convolution, MobileNet uses depthwise separable convolution throughout much of its feature extraction backbone, making it suitable for mobile and embedded computing environments.

MobileNet also introduces width and resolution multipliers to control computational requirements. The width multiplier adjusts the number of channels throughout the network, reducing the capacity of individual layers when a smaller model is required. The resolution multiplier changes the spatial dimensions of the input and intermediate feature maps. Together, these mechanisms allow developers to construct different computational configurations from a common architectural design.

MobileNetV2 extends the original approach through inverted residual blocks and linear bottlenecks. Instead of performing depthwise convolution directly on a narrow feature representation, the architecture first expands the channel dimension using pointwise convolution. Depthwise convolution then extracts spatial features in the expanded representation, followed by a linear pointwise projection that reduces the channel dimension.

The inverted residual structure differs from conventional residual blocks because it places the narrow feature representation at the beginning and end of the block, with a wider intermediate representation. When input and output dimensions are compatible, a shortcut connection allows information to pass directly between the block boundaries. This structure improves feature transformation while maintaining computational efficiency.

Linear bottlenecks are introduced because applying nonlinear activation functions to narrow feature representations can destroy important information. MobileNetV2 therefore uses a linear projection in the final stage of its inverted residual block. This design helps preserve information while reducing dimensionality, demonstrating that efficient convolutional architecture design involves more than simply reducing the number of operations.

MobileNetV3 further improves the architecture through hardware-aware network design, lightweight attention mechanisms, and optimized activation functions. Its design incorporates techniques such as squeeze-and-excitation modules and efficient nonlinear transformations. These improvements demonstrate how depthwise separable convolution can serve as the foundation for more advanced lightweight CNN architectures without requiring every component to follow an identical computational pattern.

Depthwise separable convolution is also closely related to other efficient convolution techniques. Grouped convolution divides input and output channels into separate groups, allowing each group to perform convolution independently. Unlike depthwise convolution, grouped convolution can combine information among channels within each group. Depthwise convolution represents an extreme grouping configuration in which each group contains only one input channel.

The distinction between grouped convolution and depthwise separable convolution is important when selecting an architecture. Grouped convolution reduces computational complexity while preserving some cross-channel interactions within individual groups. Depthwise convolution removes cross-channel interactions entirely during spatial filtering and relies on pointwise convolution to restore channel communication. These approaches provide different balances between computational efficiency and representational flexibility.

ShuffleNet uses grouped pointwise convolution and channel shuffling to reduce computational overhead. Channel shuffling reorganizes information between groups so that subsequent operations can access information originating from different channel groups. This design addresses the communication limitations introduced by grouped convolution and illustrates how efficient architectures must consider information flow as well as arithmetic operation counts.

Although depthwise separable convolution reduces theoretical computation, its actual inference performance depends on hardware implementation. Conventional convolution is highly optimized on many GPUs and AI accelerators because it maps efficiently to matrix multiplication and parallel execution. Depthwise convolution may involve smaller and less computationally intensive operations, which can result in lower hardware utilization on some platforms.

Memory access overhead can also reduce the expected performance improvement. Depthwise convolution frequently reads and writes intermediate feature maps between the depthwise and pointwise stages. If these operations are not efficiently fused by the inference engine, memory transfers and kernel launch overhead can become significant. Therefore, a model with fewer FLOPs does not necessarily achieve proportionally lower inference latency.

The relationship between theoretical efficiency and practical performance is particularly important in edge AI deployment. Mobile processors, embedded GPUs, and neural processing units have different computational characteristics. Some devices provide highly optimized depthwise convolution operators, while others execute conventional convolution more efficiently. Consequently, architecture selection should include actual benchmarking on the target hardware rather than relying exclusively on theoretical operation counts.

Depthwise separable convolution can also influence numerical precision and quantization behavior. Because the operation consists of separate spatial and channel transformations, each stage must be supported by the target inference runtime. FP16 and INT8 implementations may provide significant memory and computational benefits when the hardware supports efficient execution of these operations. However, quantization calibration and numerical validation remain necessary to preserve predictive accuracy.

In computer vision applications, depthwise separable convolution is especially useful when visual perception must operate under limited power, memory, and computational budgets. Mobile image classification, real-time object detection, embedded camera systems, and industrial inspection devices can benefit from lightweight feature extraction. The technique allows more computational capacity to remain available for other system functions.

In robotics and Physical AI, depthwise separable convolution can help reduce the processing burden of visual perception systems. Autonomous robots frequently execute several neural networks and sensor-processing pipelines simultaneously. Lightweight convolutional blocks can reduce the computational resources allocated to image feature extraction, leaving additional capacity for localization, mapping, object tracking, motion planning, and control.

However, efficiency should not be evaluated independently of task requirements. Depthwise separable convolution may reduce the ability of a network to learn complex interactions within individual spatial filtering operations. Although pointwise convolution restores channel communication, the decomposition imposes a particular structure on feature extraction. Depending on the dataset and application, this restriction may affect accuracy, especially when complex spatial-channel interactions are important.

The suitability of depthwise separable convolution should therefore be evaluated through controlled experiments. Candidate architectures should be compared using the same training dataset, input resolution, optimization strategy, and evaluation protocol. Relevant measurements include parameter count, FLOPs or MACs, model storage size, inference latency, throughput, peak memory usage, and task-specific accuracy. This approach reveals whether the theoretical efficiency improvements translate into practical benefits.

When implementing depthwise separable convolution in PyTorch, the depthwise operation can be constructed using a convolution layer whose number of groups equals the number of input channels. For example, a layer with 64 input channels and 64 output channels can use \`groups=64\` to perform independent spatial filtering. A subsequent convolution with a kernel size of 1 performs pointwise channel mixing and generates the required output dimensions.

The implementation must ensure that input and output tensor dimensions are compatible across both stages. Padding and stride determine the spatial dimensions produced by depthwise convolution, while the pointwise operation typically preserves those dimensions. Additional normalization and activation layers can be incorporated according to the selected architecture. Correctly configuring these components is essential for matching the intended computational structure.

Performance evaluation should include both isolated convolution blocks and complete neural networks. An individual depthwise convolution may demonstrate a significant reduction in MACs, but the complete architecture also includes normalization, activation, pooling, classification heads, and other operations. Measuring only one layer may therefore exaggerate the efficiency improvement achieved by the entire network.

Ultimately, depthwise separable convolution demonstrates how computational decomposition can improve the efficiency of deep learning architectures. By separating spatial filtering from channel mixing, it reduces redundant operations and parameter requirements while preserving much of the feature extraction capability needed for practical computer vision. Its integration into MobileNet and other lightweight architectures has established it as a fundamental technique for efficient CNN engineering and edge AI deployment.

깊이별 분리 합성곱(Depthwise Separable Convolution)은 합성곱 신경망(Convolutional Neural Networks, CNNs)의 연산 복잡도(Computational Complexity)와 파라미터 요구량(Parameter Requirements)을 줄이기 위한 중요한 아키텍처 기법이다. 기존 합성곱(Conventional Convolution)은 공간적 특징 추출(Spatial Feature Extraction)과 채널별 특징 결합(Channel-wise Feature Combination)을 동시에 수행한다. 이러한 연산은 복잡한 시각적 표현을 학습하는 데 효과적이지만, 특히 특징 맵에 많은 채널이 포함된 경우 상당한 연산량을 요구할 수 있다.

깊이별 분리 합성곱의 핵심 개념은 기존 합성곱을 깊이별 합성곱(Depthwise Convolution)과 점별 합성곱(Pointwise Convolution)이라는 두 개의 연속적인 연산으로 분해하는 것이다. 모든 공간적 관계와 채널 관계를 동시에 학습하는 대신, 아키텍처는 이러한 역할을 분리한다. 이와 같은 분해 방식은 시각적 인식 작업에 필요한 표현 능력을 상당 부분 유지하면서 중복 연산을 줄인다.

기존 합성곱 계층(Convolutional Layer)에서는 모든 출력 채널이 모든 입력 채널에 걸쳐 필터를 적용하여 생성된다. 각 필터는 모든 입력 채널에 대한 공간 커널 가중치를 포함하며, 계산된 응답을 결합하여 출력 특징 맵(Output Feature Map)을 생성한다. 이러한 연산은 네트워크가 공간적 패턴과 채널 간 관계를 동시에 학습할 수 있도록 하지만, 채널 차원이 증가할수록 필요한 파라미터와 연산량도 빠르게 증가한다.

깊이별 합성곱(Depthwise Convolution)은 각 입력 채널에 독립적인 공간 합성곱을 적용하여 이러한 연산 구조를 변경한다. 각 채널에는 고유한 공간 필터가 할당되며, 서로 다른 채널을 결합하지 않고 공간 정보를 처리한다. 예를 들어 입력 텐서(Input Tensor)에 64개의 채널이 포함되어 있다면, 깊이별 합성곱은 일반적으로 각 채널에 하나씩 총 64개의 독립적인 공간 필터를 적용한다.

깊이별 합성곱의 주요 목적은 공간적 특징을 효율적으로 추출하는 것이다. 각 필터는 해당 입력 채널 내부에서 에지(Edges), 텍스처(Textures), 국소 기울기(Local Gradients) 및 기타 공간 구조와 같은 패턴을 학습할 수 있다. 채널을 독립적으로 처리하기 때문에 기존 합성곱에서 수행되는 반복적인 채널 간 결합 연산을 방지한다. 그러나 이러한 방식은 깊이별 합성곱만으로 서로 다른 채널 사이의 새로운 관계를 학습할 수 없다는 의미이기도 하다.

점별 합성곱(Pointwise Convolution)은 채널 간 정보를 결합하여 이러한 한계를 해결한다. 점별 합성곱은 1 × 1 합성곱 커널(Convolutional Kernel)을 사용하여 각 공간적 위치의 값을 처리한다. 이 커널은 인접한 공간적 위치를 직접 조사하지는 않지만, 모든 입력 채널의 정보를 결합하여 새로운 출력 채널을 생성한다. 이를 통해 네트워크는 채널 간 관계(Channel-wise Relationships)를 학습하고 더욱 풍부한 특징 표현(Feature Representations)을 구성할 수 있다.

깊이별 합성곱과 점별 합성곱의 조합은 기존 합성곱에 대한 연산 효율적인 대안을 제공한다. 깊이별 합성곱은 각 채널 내부에서 독립적으로 공간 정보를 추출하고, 점별 합성곱은 추출된 정보를 채널 전체에 걸쳐 통합한다. 이러한 두 연산은 일반적인 설정에서 훨씬 적은 파라미터와 곱셈 누산 연산(Multiply-Accumulate Operations)을 사용하면서 기존 합성곱 계층의 기능적 역할을 상당 부분 수행한다.

기존 합성곱과 깊이별 분리 합성곱의 수학적 차이는 입력 및 출력 특징 맵의 차원을 사용하여 설명할 수 있다. 입력에 \\\\(C\\_{in}\\\\)개의 채널이 포함되고, 출력에 \\\\(C\\_{out}\\\\)개의 채널이 포함되며, 공간 커널의 크기가 \\\\(K_h \\times K_w\\\\)라고 가정하자. 출력 특징 맵의 공간적 차원은 선택된 스트라이드(Stride)와 패딩(Padding) 설정에 따라 \\\\(H\\_{out} \\times W\\_{out}\\\\)으로 표현된다.

기존 합성곱의 가중치 파라미터 수는 편향 항을 제외하면 \\\\(K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\)이다. 각 출력 채널은 모든 입력 채널에 대해 별도의 공간 커널을 필요로 한다. 따라서 파라미터 요구량은 입력 및 출력 채널 차원 모두에 비례하여 증가하며, 채널이 넓은 네트워크에서는 기존 합성곱의 연산 비용이 더욱 커진다.

깊이별 합성곱의 파라미터 수는 깊이 배수(Depth Multiplier)가 1인 경우 \\\\(K_h \\times K_w \\times C\\_{in}\\\\)이다. 각 입력 채널에는 고유한 공간 커널이 할당되며, 이 단계에서는 채널 간 결합이 발생하지 않는다. 이후 점별 합성곱은 1 × 1 커널을 사용하여 모든 입력 채널을 결합하고 원하는 출력 채널을 생성하므로 \\\\(C\\_{in} \\times C\\_{out}\\\\)개의 파라미터가 필요하다.

따라서 깊이별 분리 합성곱의 전체 파라미터 수는 편향 항을 제외하면 \\\\(K_h \\times K_w \\times C\\_{in}+C\\_{in} \\times C\\_{out}\\\\)으로 표현된다. 기존 합성곱과 비교하면 공간 커널이 1 × 1보다 크고 채널 수가 충분히 많은 경우 상당한 파라미터 감소 효과를 얻을 수 있다. 이러한 수학적 분해는 깊이별 분리 합성곱의 효율성 이점을 설명한다.

연산 비용도 유사한 관계를 따른다. 기존 합성곱은 약 \\\\(H\\_{out} \\times W\\_{out} \\times K_h \\times K_w \\times C\\_{in} \\times C\\_{out}\\\\)개의 곱셈 누산 연산(MACs)을 요구한다. 깊이별 분리 합성곱은 약 \\\\(H\\_{out} \\times W\\_{out} \\times (K_h \\times K_w \\times C\\_{in}+C\\_{in} \\times C\\_{out})\\\\)개의 MACs를 요구한다. 이러한 계산에는 활성화 함수(Activation Functions)와 정규화(Normalization)와 같은 추가 연산은 포함되지 않는다.

실제 사례로 64개의 채널을 가진 입력 특징 맵에 3 × 3 공간 커널을 적용하고 128개의 출력 채널을 생성하는 경우를 살펴보자. 기존 합성곱은 \\\\(3 \\times 3 \\times 64 \\times 128=73,728\\\\)개의 가중치 파라미터가 필요하다. 깊이별 분리 합성곱은 깊이별 단계에서 \\\\(3 \\times 3 \\times 64=576\\\\)개, 점별 단계에서 \\\\(64 \\times 128=8,192\\\\)개의 파라미터가 필요하므로 총 8,768개의 파라미터만 사용한다.

이 사례에서 깊이별 분리 합성곱은 기존 합성곱과 비교하여 합성곱 가중치 수를 약 88% 줄인다. 두 연산이 동일한 출력 공간 해상도에서 수행된다는 조건에서는 MACs 감소 비율도 동일한 가정을 따른다. 이는 엄격한 연산 및 메모리 제약 조건에서 작동하는 네트워크에 깊이별 분리 합성곱이 특히 유용한 이유를 보여준다.

출력 채널 수가 증가할수록 효율성의 이점은 더욱 커진다. 기존 합성곱은 모든 입력 및 출력 채널 조합에 대해 공간 커널을 반복적으로 적용한다. 반면 깊이별 분리 합성곱은 입력 채널당 한 번만 공간 필터링을 수행하고, 이후 상대적으로 저렴한 1 × 1 연산을 통해 채널을 혼합한다. 이러한 구조는 출력 채널마다 중복되는 공간 필터링 연산을 줄인다.

깊이 배수(Depth Multiplier)는 깊이별 합성곱에서 중요한 또 다른 개념이다. 깊이 배수는 각 입력 채널에 적용되는 독립적인 공간 필터의 개수를 결정한다. 깊이 배수가 1이면 깊이별 단계에서 각 입력 채널이 하나의 출력 채널을 생성한다. 깊이 배수가 1보다 크면 각 입력 채널이 여러 개의 출력 채널을 생성할 수 있어 공간 필터링 연산의 표현 능력이 증가한다.

깊이 배수가 \\\\(m\\\\)이라면 깊이별 단계는 \\\\(m \\times C\\_{in}\\\\)개의 채널을 생성한다. 이때 파라미터 수는 \\\\(K_h \\times K_w \\times C\\_{in} \\times m\\\\)이 된다. 이후 점별 합성곱은 이렇게 확장된 채널을 결합하여 원하는 출력 차원으로 변환한다. 깊이 배수가 커지면 특징 다양성이 향상될 수 있지만, 연산 비용도 증가하므로 응용 시스템의 요구사항에 따라 선택해야 한다.

깊이별 분리 합성곱은 신경망 블록(Neural Network Blocks)의 설계에도 영향을 미친다. 실제 아키텍처에서는 깊이별 연산과 점별 연산을 배치 정규화(Batch Normalization) 및 비선형 활성화 함수(Nonlinear Activation Functions)와 결합하는 경우가 많다. 이러한 추가 구성 요소는 최적화의 안정성을 높이고 특징 추출 과정에 비선형 변환을 도입한다. 이러한 구조를 일반적으로 깊이별 분리 합성곱 블록(Depthwise Separable Convolution Block)이라고 한다.

이러한 블록에서 활성화 함수(Activation Function)를 배치하는 위치는 표현 학습의 특성에 영향을 미칠 수 있다. 깊이별 연산 이후에 비선형 활성화를 적용하면 공간적으로 필터링된 응답이 채널 혼합 이전에 비선형 변환을 거치게 된다. 점별 합성곱 이후에 추가적인 활성화를 적용하면 통합된 표현을 다시 변환할 수 있다. 그러나 정확한 구성 방식은 아키텍처와 최적화 목표에 따라 달라진다.

MobileNet은 깊이별 분리 합성곱을 기반으로 구축된 가장 영향력 있는 CNN 아키텍처 중 하나이다. 초기 설계에서는 연산량과 모델 크기를 줄이기 위한 핵심적인 메커니즘으로 이 연산을 도입했다. MobileNet은 모든 계층에서 기존 합성곱만 사용하는 대신 특징 추출 백본(Feature Extraction Backbone)의 상당 부분에 깊이별 분리 합성곱을 활용하여 모바일 및 임베디드 컴퓨팅 환경에 적합하도록 설계되었다.

MobileNet은 또한 연산 요구량을 제어하기 위해 너비 배수(Width Multiplier)와 해상도 배수(Resolution Multiplier)를 도입한다. 너비 배수는 네트워크 전체의 채널 수를 조정하여 더 작은 모델이 필요한 경우 개별 계층의 용량을 줄인다. 해상도 배수는 입력과 중간 특징 맵의 공간적 차원을 변경한다. 이 두 가지 메커니즘을 함께 사용하면 공통된 아키텍처 설계를 기반으로 서로 다른 연산 구성을 가진 모델을 구축할 수 있다.

MobileNetV2는 역잔차 블록(Inverted Residual Blocks)과 선형 병목 구조(Linear Bottlenecks)를 도입하여 기존 접근 방식을 확장했다. 이 아키텍처는 좁은 특징 표현에 직접 깊이별 합성곱을 적용하는 대신, 먼저 점별 합성곱을 사용하여 채널 차원을 확장한다. 이후 확장된 표현에서 깊이별 합성곱으로 공간적 특징을 추출하고, 마지막으로 선형 점별 투영(Linear Pointwise Projection)을 통해 채널 차원을 줄인다.

역잔차 구조(Inverted Residual Structure)는 블록의 시작과 끝에 좁은 특징 표현을 배치하고 중간에는 더 넓은 표현을 사용하는 방식으로 기존 잔차 블록(Residual Blocks)과 차이를 보인다. 입력과 출력 차원이 호환되는 경우 지름길 연결(Shortcut Connection)을 통해 정보가 블록의 시작에서 끝까지 직접 전달될 수 있다. 이러한 구조는 연산 효율성을 유지하면서 특징 변환을 향상한다.

선형 병목 구조(Linear Bottlenecks)는 좁은 특징 표현에 비선형 활성화 함수를 적용하면 중요한 정보가 손실될 수 있다는 점을 고려하여 도입되었다. 이에 따라 MobileNetV2는 역잔차 블록의 마지막 단계에서 선형 투영(Linear Projection)을 사용한다. 이러한 설계는 차원을 줄이는 과정에서도 정보를 보존하는 데 도움을 주며, 효율적인 합성곱 아키텍처 설계가 단순히 연산량을 줄이는 것 이상의 작업임을 보여준다.

MobileNetV3는 하드웨어 인식형 네트워크 설계(Hardware-Aware Network Design), 경량 어텐션 메커니즘(Lightweight Attention Mechanisms), 최적화된 활성화 함수를 통해 아키텍처를 더욱 개선했다. 이 설계에는 Squeeze-and-Excitation 모듈과 효율적인 비선형 변환과 같은 기법이 포함된다. 이러한 개선은 모든 구성 요소가 동일한 연산 패턴을 따를 필요 없이 깊이별 분리 합성곱을 더욱 발전된 경량 CNN 아키텍처의 기반으로 활용할 수 있음을 보여준다.

깊이별 분리 합성곱은 다른 효율적인 합성곱 기법과도 밀접하게 관련되어 있다. 그룹 합성곱(Grouped Convolution)은 입력 채널과 출력 채널을 여러 그룹으로 나누어 각 그룹이 독립적으로 합성곱을 수행하도록 한다. 깊이별 합성곱과 달리 그룹 합성곱은 각 그룹 내부의 채널 간 정보를 결합할 수 있다. 깊이별 합성곱은 각 그룹에 하나의 입력 채널만 포함하는 극단적인 그룹화 구성으로 볼 수 있다.

그룹 합성곱과 깊이별 분리 합성곱의 차이를 이해하는 것은 아키텍처를 선택할 때 중요하다. 그룹 합성곱은 개별 그룹 내부의 채널 간 상호작용을 일부 유지하면서 연산 복잡도를 줄인다. 반면 깊이별 합성곱은 공간 필터링 과정에서 채널 간 상호작용을 완전히 제거하고, 점별 합성곱을 통해 채널 간 정보 전달을 복원한다. 이러한 접근 방식은 연산 효율성과 표현 유연성 사이에서 서로 다른 균형을 제공한다.

ShuffleNet은 그룹 점별 합성곱(Grouped Pointwise Convolution)과 채널 셔플링(Channel Shuffling)을 사용하여 연산 오버헤드를 줄인다. 채널 셔플링은 채널 그룹 사이의 정보를 재구성하여 후속 연산이 서로 다른 채널 그룹에서 유래한 정보에 접근할 수 있도록 한다. 이러한 설계는 그룹 합성곱에서 발생하는 정보 전달의 한계를 해결하며, 효율적인 아키텍처가 산술 연산량뿐만 아니라 정보 흐름도 고려해야 한다는 점을 보여준다.

깊이별 분리 합성곱은 이론적인 연산량을 줄이지만, 실제 추론 성능은 하드웨어 구현에 따라 달라진다. 기존 합성곱은 행렬 곱셈(Matrix Multiplication)과 병렬 실행에 효율적으로 매핑되기 때문에 많은 GPU와 AI 가속기에서 고도로 최적화되어 있다. 깊이별 합성곱은 상대적으로 작고 연산량이 적은 작업을 포함하므로 일부 플랫폼에서는 하드웨어 활용률(Hardware Utilization)이 낮아질 수 있다.

메모리 접근 오버헤드(Memory Access Overhead)도 기대했던 성능 향상을 감소시킬 수 있다. 깊이별 합성곱은 깊이별 단계와 점별 단계 사이에서 중간 특징 맵을 반복적으로 읽고 기록하는 경우가 많다. 추론 엔진(Inference Engine)이 이러한 연산을 효율적으로 융합하지 못하면 메모리 전송과 커널 실행 오버헤드(Kernel Launch Overhead)가 상당해질 수 있다. 따라서 FLOPs가 적은 모델이라고 해서 실제 추론 지연 시간이 비례하여 감소하는 것은 아니다.

이론적인 효율성과 실제 성능 사이의 관계는 엣지 AI 배포(Edge AI Deployment)에서 특히 중요하다. 모바일 프로세서, 임베디드 GPU, 신경망 처리 장치(Neural Processing Units)는 서로 다른 연산 특성을 가진다. 일부 장치는 깊이별 합성곱 연산자를 고도로 최적화하여 지원하지만, 다른 장치는 기존 합성곱을 더 효율적으로 실행할 수 있다. 따라서 아키텍처 선택은 이론적인 연산량에만 의존하지 않고 대상 하드웨어에서 실제 벤치마킹을 수행해야 한다.

깊이별 분리 합성곱은 수치 정밀도와 양자화(Quantization) 동작에도 영향을 미칠 수 있다. 이 연산은 별도의 공간 변환과 채널 변환으로 구성되므로 각 단계가 대상 추론 런타임(Inference Runtime)에서 지원되어야 한다. 하드웨어가 효율적인 실행을 지원한다면 FP16 및 INT8 구현을 통해 상당한 메모리 및 연산 효율성 향상을 얻을 수 있다. 그러나 예측 정확도를 유지하기 위해서는 양자화 보정(Quantization Calibration)과 수치적 검증(Numerical Validation)이 여전히 필요하다.

컴퓨터 비전 응용 분야에서 깊이별 분리 합성곱은 제한된 전력, 메모리, 연산 예산 내에서 시각적 지각을 수행해야 할 때 특히 유용하다. 모바일 이미지 분류(Mobile Image Classification), 실시간 객체 탐지(Real-Time Object Detection), 임베디드 카메라 시스템(Embedded Camera Systems), 산업용 검사 장치(Industrial Inspection Devices)는 경량 특징 추출을 통해 이점을 얻을 수 있다. 이 기법은 시스템의 다른 기능에 더 많은 연산 자원을 할당할 수 있도록 한다.

로보틱스와 물리적 AI(Physical AI)에서도 깊이별 분리 합성곱은 시각적 지각 시스템의 처리 부담을 줄이는 데 도움을 줄 수 있다. 자율 로봇은 여러 신경망과 센서 처리 파이프라인을 동시에 실행하는 경우가 많다. 경량 합성곱 블록은 이미지 특징 추출에 할당되는 연산 자원을 줄여 위치 추정(Localization), 지도 작성(Mapping), 객체 추적(Object Tracking), 동작 계획(Motion Planning), 제어(Control)에 더 많은 연산 용량을 제공할 수 있다.

그러나 효율성은 작업 요구사항과 분리하여 평가해서는 안 된다. 깊이별 분리 합성곱은 개별 공간 필터링 연산에서 복잡한 상호작용을 학습하는 네트워크의 능력을 제한할 수 있다. 점별 합성곱이 채널 간 정보 전달을 복원하더라도, 이러한 분해 방식은 특징 추출에 특정한 구조적 제약을 부여한다. 데이터셋과 응용 분야에 따라 복잡한 공간 및 채널 간 상호작용이 중요한 경우 정확도에 영향을 미칠 수 있다.

따라서 깊이별 분리 합성곱의 적합성은 통제된 실험(Controlled Experiments)을 통해 평가해야 한다. 후보 아키텍처는 동일한 학습 데이터셋, 입력 해상도, 최적화 전략, 평가 프로토콜을 사용하여 비교해야 한다. 관련 측정 지표에는 파라미터 수, FLOPs 또는 MACs, 모델 저장 크기, 추론 지연 시간, 처리량, 최대 메모리 사용량, 작업별 정확도가 포함된다. 이러한 접근 방식은 이론적인 효율성 향상이 실제 환경에서도 이점으로 이어지는지 확인할 수 있도록 한다.

PyTorch에서 깊이별 분리 합성곱을 구현할 때는 입력 채널 수와 그룹 수를 동일하게 설정한 합성곱 계층을 사용하여 깊이별 연산을 구성할 수 있다. 예를 들어 64개의 입력 채널과 64개의 출력 채널을 가진 계층은 \`groups=64\`를 사용하여 독립적인 공간 필터링을 수행할 수 있다. 이후 커널 크기가 1인 합성곱 계층을 사용하여 점별 채널 혼합을 수행하고 필요한 출력 차원을 생성할 수 있다.

구현 과정에서는 두 단계 사이의 입력 및 출력 텐서 차원이 서로 호환되는지 확인해야 한다. 패딩과 스트라이드는 깊이별 합성곱이 생성하는 공간 차원을 결정하며, 점별 연산은 일반적으로 해당 차원을 유지한다. 선택된 아키텍처에 따라 추가적인 정규화 및 활성화 계층을 포함할 수 있다. 이러한 구성 요소를 올바르게 설정하는 것은 의도한 연산 구조를 구현하는 데 필수적이다.

성능 평가는 개별 합성곱 블록과 전체 신경망 모두를 대상으로 수행해야 한다. 개별 깊이별 합성곱은 MACs를 상당히 줄이는 결과를 보여줄 수 있지만, 전체 아키텍처에는 정규화, 활성화, 풀링(Pooling), 분류 헤드 및 기타 연산도 포함된다. 따라서 하나의 계층만 측정하면 전체 네트워크에서 달성되는 효율성 향상을 실제보다 크게 평가할 수 있다.

궁극적으로 깊이별 분리 합성곱은 연산 분해(Computational Decomposition)가 딥러닝 아키텍처의 효율성을 어떻게 향상할 수 있는지 보여준다. 공간 필터링과 채널 혼합을 분리함으로써 실제 컴퓨터 비전에 필요한 특징 추출 능력을 상당 부분 유지하면서 중복 연산과 파라미터 요구량을 줄인다. MobileNet 및 기타 경량 아키텍처에 통합된 이 기법은 효율적인 CNN 엔지니어링과 엣지 AI 배포를 위한 핵심 기술로 자리 잡았다.

## 13.03 Pruning and Sparsity [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Pruning and sparsity are important techniques for improving the computational and storage efficiency of Convolutional Neural Networks (CNNs). Modern CNN architectures can contain millions or even billions of parameters, creating substantial requirements for memory, computation, energy, and inference time. However, not every parameter contributes equally to the final prediction. Some weights, filters, channels, or network components may have relatively little influence on model performance. Pruning attempts to remove unnecessary components while preserving the essential representational capabilities of the network.

The fundamental principle of pruning is based on the observation that neural networks often contain redundant parameters. During training, a model learns many numerical relationships that contribute to feature extraction and prediction. However, some learned weights may have very small magnitudes or limited influence on the output. Removing these less important parameters can reduce model complexity without necessarily causing a significant reduction in predictive accuracy. This property makes pruning a useful approach to neural network compression.

Sparsity describes the proportion of elements in a tensor or parameter matrix that are equal to zero. A dense neural network contains relatively few zero-valued parameters, whereas a sparse network contains a larger proportion of zero values. Pruning creates sparsity by setting selected weights or structural components to zero. For example, if a network contains one million parameters and 700,000 are set to zero, its parameter sparsity is 70 percent. The remaining 300,000 parameters represent the nonzero portion of the model.

It is important to distinguish sparsity from actual model size reduction. Setting weights to zero does not automatically reduce the storage requirements of a conventional dense tensor representation. The tensor may still reserve memory for every original parameter, including zero-valued elements. To achieve physical storage reduction, sparse representations or compression formats must be used. Similarly, computational acceleration requires inference hardware and software that can efficiently skip zero-valued operations.

Pruning can be applied at different structural levels of a neural network. Unstructured pruning removes individual weights from the network, creating irregular patterns of zero values within parameter tensors. Structured pruning removes larger components such as entire filters, channels, neurons, or convolutional blocks. These approaches produce different sparsity patterns and have different implications for model compression, hardware compatibility, and inference acceleration.

Unstructured pruning is one of the most direct approaches to introducing sparsity into CNNs. Individual weights are selected according to an importance criterion and replaced with zeros. This process can achieve very high sparsity while retaining much of the original network structure. Because individual parameters are removed independently, the resulting weight matrices may contain irregular distributions of nonzero values. Such patterns can be difficult for conventional hardware to process efficiently.

Magnitude-based pruning is a widely used unstructured pruning technique. It assumes that weights with smaller absolute values generally contribute less to the network\'s output than weights with larger magnitudes. The absolute value of each parameter is calculated, and weights below a selected threshold are set to zero. This approach is computationally inexpensive and straightforward to implement, making it a common starting point for neural network compression experiments.

However, weight magnitude is only an approximation of parameter importance. A small weight may still contribute significantly when it participates in an important feature representation or interacts with other network parameters. Conversely, a relatively large weight may have limited influence on the final prediction. Therefore, magnitude-based pruning should be treated as a practical heuristic rather than a mathematically complete measure of network importance.

Structured pruning focuses on removing complete architectural components instead of individual parameters. In CNNs, common targets include convolutional filters, output channels, input channels, and entire network blocks. Removing a complete output channel can reduce the dimensionality of subsequent layers, leading to smaller tensor operations and reduced computational requirements. This makes structured pruning particularly attractive for deployment on conventional CPUs, GPUs, and embedded accelerators.

Filter pruning removes entire convolutional filters from a layer. Each filter is responsible for generating a corresponding output feature map. When a filter is removed, its associated output channel can also be removed from subsequent operations. This reduces both the number of parameters and the number of computations performed by the network. Filter pruning can therefore produce a smaller dense architecture that is easier to execute using existing inference libraries.

Channel pruning extends this idea by removing complete feature channels from intermediate representations. A CNN may initially contain many channels, but some channels can learn similar or redundant visual information. Removing selected channels reduces the width of feature maps and decreases the computational cost of subsequent convolutional layers. However, channel dependencies must be considered carefully because removing a channel from one layer generally requires corresponding adjustments to connected layers.

Structured pruning can also target entire network blocks or repeated computational units. This is particularly useful in architectures containing many residual blocks, bottleneck modules, or repeated feature extraction stages. Removing a complete block can reduce network depth and simplify the inference graph. However, such pruning may cause more substantial changes to the learned representation and generally requires careful evaluation and fine-tuning.

Different pruning criteria can be used to determine which parameters or structures should be removed. Magnitude-based criteria are simple and efficient, but other approaches consider gradients, activation statistics, sensitivity measurements, or changes in validation performance. Gradient-based importance estimates how strongly the loss function responds to a parameter change. Activation-based criteria examine how frequently or strongly particular channels contribute to the network\'s intermediate representations.

Sensitivity analysis evaluates how much model performance changes when selected parameters or structural components are removed. A component that causes a substantial increase in validation loss may be important, whereas a component whose removal has little effect may be a suitable pruning candidate. Although sensitivity-based methods can provide more informative estimates, they may require additional computation and repeated evaluation.

Global pruning and layer-wise pruning represent two different strategies for distributing sparsity throughout a network. Layer-wise pruning applies a specified sparsity ratio independently to each layer. Global pruning evaluates parameters across multiple layers and removes the least important weights according to a common criterion. Global pruning can allocate different sparsity levels to different layers, potentially preserving important feature extraction stages while compressing less sensitive components.

Uniform pruning is easy to configure and provides a consistent sparsity target across layers. However, CNN layers do not necessarily have equal importance or redundancy. Early convolutional layers often capture fundamental visual information such as edges, textures, and local patterns. Later layers learn more abstract semantic representations. Applying identical pruning ratios to every layer may therefore damage some stages more severely than others.

A layer-adaptive pruning strategy attempts to account for these differences. Layers with greater redundancy may receive higher pruning ratios, while sensitive layers retain more parameters. The appropriate allocation depends on the network architecture, training dataset, input resolution, and target application. A carefully selected pruning schedule can provide a better balance between compression and predictive performance than a fixed sparsity ratio.

Pruning is frequently performed through an iterative process rather than removing a large proportion of parameters in a single operation. In iterative pruning, a relatively small group of weights or structural components is removed at each stage. The network is then fine-tuned to adapt to the modified architecture. This process continues until the desired sparsity or computational reduction is achieved.

Fine-tuning is important because pruning changes the parameter configuration of the trained network. Even when removed parameters appear relatively unimportant, their absence can alter the numerical behavior of subsequent layers. Fine-tuning allows the remaining parameters to adjust and compensate for the removed components. The optimization process can help recover accuracy and improve the stability of the compressed model.

The relationship between pruning and retraining is closely associated with the broader concept of network overparameterization. Large neural networks frequently contain more parameters than are strictly necessary to represent a particular task. Pruning attempts to identify a smaller effective network within the original model. Fine-tuning then allows this reduced network to reorganize its remaining parameters and maintain useful predictive capabilities.

Pruning schedules determine how sparsity increases during training or compression. A gradual pruning schedule progressively removes parameters over multiple training epochs. This approach allows the network to adapt continuously rather than experiencing a sudden reduction in capacity. Gradual pruning is commonly used when model accuracy is sensitive to structural changes or when relatively high sparsity is required.

One-shot pruning removes a selected proportion of parameters in a single operation. It is relatively simple and can be useful for initial compression experiments or when a model must be optimized quickly. However, aggressive one-shot pruning may cause a substantial loss of accuracy because the network has limited opportunity to adapt to the removed parameters. The choice between gradual and one-shot pruning depends on the required compression level and available training resources.

Pruning is also related to the lottery ticket hypothesis, which proposes that large randomly initialized neural networks may contain smaller subnetworks capable of achieving comparable performance when trained appropriately. These subnetworks are sometimes described as winning tickets. Research based on this hypothesis investigates whether a sufficiently large network contains sparse structures that can independently learn the target task. Although this perspective has influenced pruning research, identifying effective subnetworks remains dependent on the model, dataset, and training procedure.

The practical benefits of pruning depend on how the resulting sparse model is represented and executed. Unstructured pruning can reduce the number of nonzero weights substantially, but ordinary dense matrix operations may still process the zero values. Without sparse computation support, inference latency may remain almost unchanged. Therefore, sparsity alone should not be interpreted as evidence of actual computational acceleration.

Sparse storage formats address part of this limitation by storing only nonzero values together with information describing their positions. Formats such as compressed sparse row and compressed sparse column representations are commonly used in sparse matrix computation. These representations can reduce storage requirements when sparsity is sufficiently high, although indexing information introduces additional overhead. For small tensors or low sparsity ratios, sparse storage may even require more memory than dense representation.

Hardware support is another important consideration. GPUs and specialized AI accelerators are optimized for particular computational patterns. Irregular sparsity can reduce parallel execution efficiency because processing elements may perform different amounts of work. Structured sparsity is often easier to exploit because entire channels or filters can be removed while preserving regular tensor dimensions. This is one reason structured pruning is frequently preferred for practical CNN deployment.

Some hardware platforms provide dedicated support for specific sparse execution patterns. For example, NVIDIA GPUs with supported Tensor Core architectures can accelerate certain structured sparsity configurations, including supported 2:4 sparsity patterns. In this arrangement, at least two of every four values in the relevant groups are zero, subject to the hardware\'s supported layout and execution requirements. Such hardware-specific constraints demonstrate that useful sparsity must be designed around the capabilities of the target platform.

Pruning can also be combined with quantization to achieve additional model compression. Pruning reduces the number of retained parameters or structural components, while quantization reduces the number of bits used to represent weights and activations. When combined appropriately, these techniques can reduce storage requirements and improve inference efficiency. However, the order and interaction of pruning and quantization can influence model accuracy and deployment compatibility.

Knowledge distillation provides another complementary technique for improving the quality of pruned models. A larger teacher network can guide a smaller or pruned student network through its output distributions or intermediate feature representations. This additional learning signal can help the compressed model preserve useful information that might otherwise be lost during pruning. Distillation is particularly relevant when the target model must satisfy strict resource constraints while maintaining acceptable accuracy.

The effectiveness of pruning must be evaluated using multiple performance measurements. Parameter count and sparsity ratio describe the structural changes, while model file size indicates the actual storage requirements. FLOPs or MACs estimate computational complexity, and inference latency measures real execution time. Peak memory usage, throughput, energy consumption, and task-specific accuracy provide additional information about deployment suitability.

Sparsity ratio is commonly calculated as the number of zero-valued parameters divided by the total number of parameters. A model with 80 percent sparsity has 80 percent of its parameter values set to zero. However, this percentage does not directly describe the reduction in model size or inference time. The actual benefit depends on the storage format, sparse execution support, pruning structure, and hardware implementation.

Accuracy degradation should be examined throughout the pruning process. Classification models can be evaluated using accuracy, precision, recall, and F1-score. Object detection models require measurements such as mean Average Precision and Intersection over Union, while segmentation models may use mean Intersection over Union and Dice scores. These task-specific measurements reveal whether pruning removes parameters that are important for the intended visual recognition task.

For industrial inspection, pruning must preserve sensitivity to small defects and unusual visual patterns. A model may maintain high overall accuracy while becoming less effective at recognizing rare but operationally important defects. Therefore, evaluation should include representative defect categories, difficult visual conditions, and relevant subgroup performance. Compression should not compromise the reliability required by the production process.

In robotics and Physical AI, pruning can help reduce the computational burden of visual perception models operating on edge devices. Autonomous robots frequently share computing resources among object detection, localization, mapping, tracking, and navigation. Reducing the computational cost of individual CNN components can provide additional capacity for other perception and control functions. Nevertheless, real-time latency and worst-case response behavior must remain within operational requirements.

A practical pruning workflow begins with a trained baseline model and a reproducible evaluation environment. The original model\'s parameter count, storage size, FLOPs, latency, memory consumption, and predictive performance should be recorded. A pruning strategy is then selected according to the target hardware and compression objectives. After pruning, the model is fine-tuned, evaluated, and exported for deployment testing.

The pruning process should be repeated with different sparsity levels or structural configurations to identify the most appropriate trade-off. A model with 50 percent sparsity may retain nearly all of its original accuracy, while a model with 90 percent sparsity may experience substantial degradation. The relationship is not necessarily linear, and different layers can respond differently to the same pruning ratio. Controlled experiments are therefore essential for identifying a suitable operating point.

Reproducibility is also important when comparing pruning strategies. Experiments should use consistent random seeds, dataset splits, preprocessing configurations, optimization settings, and evaluation procedures whenever possible. The pruning masks, selected thresholds, removed channels, and fine-tuning configurations should be recorded. These records allow engineers to understand how compression decisions influenced the final model.

Deployment validation must confirm that pruning benefits are preserved after model export. A framework may retain zero-valued weights in a dense representation even when the training framework identifies the model as sparse. Similarly, an inference engine may not support the specific sparse operator pattern generated during pruning. The exported model should therefore be benchmarked using the actual deployment runtime and target hardware.

Ultimately, pruning and sparsity provide a systematic approach to reducing neural network redundancy. By removing less important weights or structural components, engineers can create more compact CNN architectures while retaining the essential information required for visual recognition. However, effective compression requires more than increasing the percentage of zero-valued parameters. It requires appropriate pruning criteria, fine-tuning, hardware-aware representation, and rigorous evaluation. When integrated with quantization, knowledge distillation, and optimized inference engines, pruning becomes an important component of efficient CNN engineering and practical Edge AI deployment.

가지치기(Pruning)와 희소성(Sparsity)은 합성곱 신경망(Convolutional Neural Networks, CNNs)의 연산 및 저장 효율성을 향상시키기 위한 중요한 기법이다. 최신 CNN 아키텍처는 수백만 개에서 수십억 개에 이르는 파라미터를 포함할 수 있으며, 이로 인해 메모리, 연산, 에너지, 추론 시간에 상당한 자원이 필요하다. 그러나 모든 파라미터가 최종 예측에 동일하게 기여하는 것은 아니다. 일부 가중치, 필터, 채널 또는 네트워크 구성 요소는 모델 성능에 미치는 영향이 상대적으로 작을 수 있다. 가지치기는 모델의 핵심적인 표현 능력을 유지하면서 불필요한 구성 요소를 제거하는 것을 목표로 한다.

가지치기의 기본 원리는 신경망이 일반적으로 중복된 파라미터(Redundant Parameters)를 포함한다는 관찰에 기반한다. 학습 과정에서 모델은 특징 추출과 예측에 기여하는 다양한 수치적 관계를 학습한다. 그러나 학습된 일부 가중치는 크기가 매우 작거나 출력에 미치는 영향이 제한적일 수 있다. 이러한 중요도가 낮은 파라미터를 제거하면 예측 정확도를 크게 떨어뜨리지 않으면서 모델 복잡도를 줄일 수 있다. 이러한 특성 때문에 가지치기는 신경망 압축(Neural Network Compression)을 위한 유용한 접근 방식이다.

희소성(Sparsity)은 텐서(Tensor) 또는 파라미터 행렬(Parameter Matrix)에서 값이 0인 원소가 차지하는 비율을 의미한다. 밀집 신경망(Dense Neural Network)은 일반적으로 0인 파라미터가 상대적으로 적은 반면, 희소 신경망(Sparse Neural Network)은 0인 값의 비율이 더 높다. 가지치기는 선택된 가중치나 구조적 구성 요소를 0으로 설정하여 희소성을 생성한다. 예를 들어 네트워크가 100만 개의 파라미터를 포함하고 이 중 70만 개를 0으로 설정하면 희소성은 70%가 된다. 나머지 30만 개의 파라미터는 0이 아닌 값으로 구성된 모델의 유효 파라미터를 나타낸다.

희소성과 실제 모델 크기 감소(Actual Model Size Reduction)는 구분하는 것이 중요하다. 가중치를 0으로 설정하더라도 기존의 밀집 텐서 표현(Dense Tensor Representation)을 사용하면 저장 공간이 자동으로 줄어들지는 않는다. 텐서는 0으로 설정된 원소를 포함하여 기존의 모든 파라미터를 위한 메모리를 계속 확보할 수 있다. 실제 저장 공간을 줄이려면 희소 표현(Sparse Representation)이나 압축 형식(Compression Format)을 사용해야 한다. 마찬가지로 연산 가속을 얻으려면 추론 하드웨어와 소프트웨어가 0인 값을 효율적으로 건너뛸 수 있어야 한다.

가지치기는 신경망의 서로 다른 구조적 수준에 적용할 수 있다. 비구조적 가지치기(Unstructured Pruning)는 네트워크에서 개별 가중치를 제거하여 파라미터 텐서 내부에 불규칙한 0 값의 패턴을 생성한다. 구조적 가지치기(Structured Pruning)는 전체 필터, 채널, 뉴런 또는 합성곱 블록과 같은 더 큰 구성 요소를 제거한다. 이러한 접근 방식은 서로 다른 희소성 패턴을 생성하며 모델 압축, 하드웨어 호환성, 추론 가속 측면에서도 서로 다른 영향을 미친다.

비구조적 가지치기(Unstructured Pruning)는 CNN에 희소성을 도입하는 가장 직접적인 방법 중 하나이다. 중요도 기준(Importance Criterion)에 따라 개별 가중치를 선택하고 해당 값을 0으로 대체한다. 이 과정은 원래 네트워크 구조의 상당 부분을 유지하면서도 매우 높은 희소성을 달성할 수 있다. 개별 파라미터를 독립적으로 제거하기 때문에 결과적으로 생성되는 가중치 행렬에는 불규칙한 형태의 0이 아닌 값들이 분포할 수 있다. 이러한 패턴은 기존 하드웨어에서 효율적으로 처리하기 어려울 수 있다.

크기 기반 가지치기(Magnitude-Based Pruning)는 널리 사용되는 비구조적 가지치기 기법이다. 이 방법은 절댓값이 작은 가중치가 절댓값이 큰 가중치보다 일반적으로 네트워크 출력에 기여하는 정도가 낮다는 가정에 기반한다. 각 파라미터의 절댓값을 계산하고 선택한 임계값(Threshold)보다 작은 가중치를 0으로 설정한다. 이 방법은 연산 비용이 낮고 구현이 간단하므로 신경망 압축 실험의 일반적인 출발점으로 활용된다.

그러나 가중치 크기(Weight Magnitude)는 파라미터 중요도를 추정하기 위한 근사치에 불과하다. 작은 가중치라도 중요한 특징 표현에 참여하거나 다른 네트워크 파라미터와 상호작용하는 경우 상당한 영향을 미칠 수 있다. 반대로 상대적으로 큰 가중치라도 최종 예측에 미치는 영향은 제한적일 수 있다. 따라서 크기 기반 가지치기는 네트워크 중요도를 완전하게 측정하는 수학적 기준이 아니라 실용적인 휴리스틱(Heuristic)으로 이해해야 한다.

구조적 가지치기(Structured Pruning)는 개별 파라미터 대신 완전한 아키텍처 구성 요소를 제거하는 데 중점을 둔다. CNN에서는 합성곱 필터(Convolutional Filters), 출력 채널(Output Channels), 입력 채널(Input Channels), 전체 네트워크 블록(Network Blocks)이 일반적인 제거 대상이다. 출력 채널 전체를 제거하면 후속 계층의 차원도 줄일 수 있어 더 작은 텐서 연산과 연산량 감소로 이어진다. 이러한 특성 때문에 구조적 가지치기는 기존 CPU, GPU, 임베디드 가속기에 배포할 때 특히 유용하다.

필터 가지치기(Filter Pruning)는 계층에서 전체 합성곱 필터를 제거한다. 각 필터는 해당 출력 특징 맵(Output Feature Map)을 생성하는 역할을 한다. 필터가 제거되면 이에 대응하는 출력 채널도 후속 연산에서 제거할 수 있다. 이를 통해 파라미터 수와 네트워크가 수행하는 연산량을 모두 줄일 수 있다. 따라서 필터 가지치기는 기존 추론 라이브러리를 사용하여 실행하기 쉬운 더 작은 밀집 아키텍처(Dense Architecture)를 생성할 수 있다.

채널 가지치기(Channel Pruning)는 중간 표현(Intermediate Representations)에서 전체 특징 채널(Feature Channels)을 제거하는 방식으로 이러한 개념을 확장한다. CNN은 처음에 많은 채널을 포함할 수 있지만, 일부 채널은 유사하거나 중복된 시각 정보를 학습할 수 있다. 선택된 채널을 제거하면 특징 맵의 너비가 줄어들고 후속 합성곱 계층의 연산 비용도 감소한다. 다만 하나의 계층에서 채널을 제거하면 일반적으로 연결된 계층도 이에 맞게 조정해야 하므로 채널 간 종속성을 신중하게 고려해야 한다.

구조적 가지치기는 전체 네트워크 블록이나 반복적인 연산 단위를 대상으로 할 수도 있다. 이러한 방식은 다수의 잔차 블록(Residual Blocks), 병목 모듈(Bottleneck Modules), 반복적인 특징 추출 단계로 구성된 아키텍처에서 특히 유용하다. 전체 블록을 제거하면 네트워크 깊이를 줄이고 추론 그래프(Inference Graph)를 단순화할 수 있다. 그러나 이러한 가지치기는 학습된 표현에 더 큰 변화를 일으킬 수 있으므로 일반적으로 신중한 평가와 미세 조정(Fine-Tuning)이 필요하다.

네트워크에서 어떤 파라미터나 구조를 제거할지 결정하기 위해 다양한 가지치기 기준(Pruning Criteria)을 사용할 수 있다. 크기 기반 기준은 간단하고 효율적이지만, 다른 접근 방식은 기울기(Gradients), 활성화 통계(Activation Statistics), 민감도 측정(Sensitivity Measurements), 검증 성능 변화 등을 고려한다. 기울기 기반 중요도 추정은 파라미터 변화에 손실 함수(Loss Function)가 얼마나 민감하게 반응하는지 평가한다. 활성화 기반 기준은 특정 채널이 네트워크의 중간 표현에 얼마나 자주 또는 강하게 기여하는지 분석한다.

민감도 분석(Sensitivity Analysis)은 선택된 파라미터나 구조적 구성 요소를 제거했을 때 모델 성능이 얼마나 변화하는지 평가한다. 특정 구성 요소를 제거했을 때 검증 손실(Validation Loss)이 크게 증가한다면 해당 구성 요소는 중요할 가능성이 높다. 반대로 제거하더라도 성능에 거의 영향을 미치지 않는 구성 요소는 가지치기 대상이 될 수 있다. 민감도 기반 방법은 더 유용한 중요도 추정치를 제공할 수 있지만, 추가 연산과 반복적인 평가가 필요할 수 있다.

전역 가지치기(Global Pruning)와 계층별 가지치기(Layer-wise Pruning)는 네트워크 전체에 희소성을 분배하는 서로 다른 전략이다. 계층별 가지치기는 각 계층에 독립적으로 지정된 희소성 비율을 적용한다. 전역 가지치기는 여러 계층의 파라미터를 함께 평가하고 공통된 중요도 기준에 따라 중요도가 가장 낮은 가중치를 제거한다. 전역 가지치기는 계층마다 서로 다른 희소성 수준을 할당할 수 있으므로 중요한 특징 추출 단계는 보존하면서 민감도가 낮은 구성 요소를 더 많이 압축할 수 있다.

균일 가지치기(Uniform Pruning)는 설정하기 쉽고 각 계층에 일관된 희소성 목표를 제공한다. 그러나 CNN의 모든 계층이 동일한 중요도나 중복성을 갖는 것은 아니다. 초기 합성곱 계층은 일반적으로 에지, 텍스처, 국소 패턴과 같은 기본적인 시각 정보를 추출한다. 후반부 계층은 더욱 추상적인 의미론적 표현(Semantic Representations)을 학습한다. 따라서 모든 계층에 동일한 가지치기 비율을 적용하면 일부 단계의 성능이 다른 단계보다 더 심각하게 손상될 수 있다.

계층 적응형 가지치기(Layer-Adaptive Pruning)는 이러한 차이를 고려하려는 전략이다. 중복성이 높은 계층에는 더 높은 가지치기 비율을 적용하고, 민감한 계층에는 더 많은 파라미터를 유지한다. 적절한 비율 배분은 네트워크 아키텍처, 학습 데이터셋, 입력 해상도, 대상 응용 분야에 따라 달라진다. 신중하게 설정된 가지치기 일정(Pruning Schedule)은 고정된 희소성 비율보다 압축과 예측 성능 사이에서 더 나은 균형을 제공할 수 있다.

가지치기는 많은 파라미터를 한 번에 제거하기보다 반복적인 과정으로 수행되는 경우가 많다. 반복적 가지치기(Iterative Pruning)에서는 각 단계에서 비교적 적은 수의 가중치나 구조적 구성 요소를 제거한다. 이후 수정된 아키텍처에 적응할 수 있도록 네트워크를 미세 조정한다. 이 과정은 원하는 희소성 또는 연산량 감소 수준에 도달할 때까지 반복된다.

미세 조정(Fine-Tuning)은 가지치기가 학습된 네트워크의 파라미터 구성을 변경하기 때문에 중요하다. 제거된 파라미터가 상대적으로 중요하지 않아 보이더라도 해당 파라미터의 부재는 후속 계층의 수치적 동작을 변화시킬 수 있다. 미세 조정을 통해 남아 있는 파라미터는 이러한 변화에 적응하고 제거된 구성 요소를 보완할 수 있다. 이러한 최적화 과정은 정확도를 회복하고 압축된 모델의 안정성을 향상하는 데 도움을 준다.

가지치기와 재학습(Retraining)의 관계는 네트워크 과잉 매개변수화(Network Overparameterization)라는 더 넓은 개념과 밀접하게 연결되어 있다. 대규모 신경망은 특정 작업을 표현하는 데 반드시 필요한 것보다 더 많은 파라미터를 포함하는 경우가 많다. 가지치기는 원래 모델 내부에서 더 작은 유효 네트워크(Effective Network)를 찾아내는 것을 목표로 한다. 이후 미세 조정을 통해 축소된 네트워크가 남아 있는 파라미터를 재구성하고 유용한 예측 능력을 유지하도록 한다.

가지치기 일정(Pruning Schedule)은 학습 또는 압축 과정에서 희소성이 증가하는 방식을 결정한다. 점진적 가지치기(Gradual Pruning)는 여러 학습 에포크(Epochs)에 걸쳐 파라미터를 단계적으로 제거한다. 이러한 접근 방식은 네트워크가 갑작스러운 용량 감소를 경험하는 대신 지속적으로 적응할 수 있도록 한다. 점진적 가지치기는 모델 정확도가 구조적 변화에 민감하거나 상대적으로 높은 희소성이 필요한 경우 일반적으로 사용된다.

일회성 가지치기(One-Shot Pruning)는 선택된 비율의 파라미터를 한 번의 작업으로 제거한다. 구현이 비교적 간단하며 초기 압축 실험이나 모델을 신속하게 최적화해야 하는 경우 유용하다. 그러나 공격적인 일회성 가지치기는 네트워크가 제거된 파라미터에 적응할 기회가 제한되기 때문에 정확도가 크게 떨어질 수 있다. 점진적 방식과 일회성 방식 중 어떤 것을 선택할지는 필요한 압축 수준과 사용 가능한 학습 자원에 따라 달라진다.

가지치기는 로터리 티켓 가설(Lottery Ticket Hypothesis)과도 관련이 있다. 이 가설은 대규모 무작위 초기화 신경망(Randomly Initialized Neural Networks) 내부에 적절하게 학습하면 유사한 성능을 달성할 수 있는 더 작은 서브네트워크(Subnetworks)가 존재할 수 있다고 제안한다. 이러한 서브네트워크는 종종 위닝 티켓(Winning Tickets)이라고 불린다. 이 가설을 기반으로 한 연구는 충분히 큰 네트워크 내부에 대상 작업을 독립적으로 학습할 수 있는 희소 구조가 존재하는지 조사한다. 이 관점은 가지치기 연구에 영향을 미쳤지만, 효과적인 서브네트워크를 식별하는 과정은 여전히 모델, 데이터셋, 학습 절차에 따라 달라진다.

가지치기의 실질적인 이점은 결과적으로 생성된 희소 모델이 어떻게 표현되고 실행되는지에 따라 달라진다. 비구조적 가지치기는 0이 아닌 가중치의 수를 상당히 줄일 수 있지만, 일반적인 밀집 행렬 연산(Dense Matrix Operations)은 여전히 0인 값까지 처리할 수 있다. 희소 연산 지원이 없다면 추론 지연 시간은 거의 변하지 않을 수 있다. 따라서 희소성 자체를 실제 연산 가속의 증거로 해석해서는 안 된다.

희소 저장 형식(Sparse Storage Formats)은 0이 아닌 값과 해당 값의 위치를 설명하는 정보를 함께 저장하여 이러한 한계를 일부 해결한다. 압축 희소 행(Compressed Sparse Row) 및 압축 희소 열(Compressed Sparse Column) 표현은 희소 행렬 연산에서 일반적으로 사용된다. 이러한 표현 방식은 희소성이 충분히 높은 경우 저장 요구량을 줄일 수 있지만, 인덱싱 정보로 인해 추가적인 오버헤드가 발생한다. 작은 텐서나 희소성 비율이 낮은 경우에는 희소 저장 방식이 밀집 표현보다 더 많은 메모리를 사용할 수도 있다.

하드웨어 지원(Hardware Support)도 중요한 고려사항이다. GPU와 특수 AI 가속기는 특정 연산 패턴에 최적화되어 있다. 불규칙한 희소성은 연산 요소마다 수행하는 작업량이 달라질 수 있기 때문에 병렬 실행 효율성을 떨어뜨릴 수 있다. 구조적 희소성(Structured Sparsity)은 전체 채널이나 필터를 제거하면서도 규칙적인 텐서 차원을 유지할 수 있으므로 활용하기가 더 쉽다. 이러한 이유로 실제 CNN 배포에서는 구조적 가지치기가 자주 선호된다.

일부 하드웨어 플랫폼은 특정 희소 실행 패턴에 대한 전용 지원 기능을 제공한다. 예를 들어, 지원되는 Tensor Core 아키텍처를 갖춘 NVIDIA GPU는 지원되는 2:4 희소성 패턴을 포함한 특정 구조적 희소성 구성을 가속할 수 있다. 이 구성에서는 하드웨어가 지원하는 레이아웃과 실행 조건에 따라 관련 그룹의 네 개 값 중 최소 두 개가 0이 된다. 이러한 하드웨어별 제약은 유용한 희소성을 구현하려면 대상 플랫폼의 기능을 고려해야 한다는 점을 보여준다.

가지치기는 추가적인 모델 압축을 위해 양자화(Quantization)와 결합할 수도 있다. 가지치기는 유지되는 파라미터 또는 구조적 구성 요소의 수를 줄이는 반면, 양자화는 가중치와 활성화를 표현하는 데 사용되는 비트 수를 줄인다. 두 기법을 적절하게 결합하면 저장 요구량을 줄이고 추론 효율성을 향상할 수 있다. 그러나 가지치기와 양자화의 적용 순서 및 상호작용은 모델 정확도와 배포 호환성에 영향을 미칠 수 있다.

지식 증류(Knowledge Distillation)는 가지치기된 모델의 품질을 향상하기 위해 함께 사용할 수 있는 또 다른 기법이다. 더 큰 교사 네트워크(Teacher Network)는 출력 분포(Output Distributions) 또는 중간 특징 표현(Intermediate Feature Representations)을 통해 더 작거나 가지치기된 학생 네트워크(Student Network)를 지도할 수 있다. 이러한 추가적인 학습 신호는 압축 과정에서 손실될 수 있는 유용한 정보를 보존하는 데 도움을 준다. 지식 증류는 허용 가능한 정확도를 유지하면서 엄격한 자원 제약을 충족해야 하는 대상 모델에서 특히 유용하다.

가지치기의 효과는 여러 성능 측정 지표를 사용하여 평가해야 한다. 파라미터 수와 희소성 비율(Sparsity Ratio)은 구조적 변화를 설명하고, 모델 파일 크기(Model File Size)는 실제 저장 요구량을 나타낸다. FLOPs 또는 MACs는 연산 복잡도를 추정하며, 추론 지연 시간(Inference Latency)은 실제 실행 시간을 측정한다. 최대 메모리 사용량(Peak Memory Usage), 처리량(Throughput), 에너지 소비(Energy Consumption), 작업별 정확도(Task-Specific Accuracy)는 배포 적합성에 대한 추가 정보를 제공한다.

희소성 비율(Sparsity Ratio)은 일반적으로 0인 파라미터의 수를 전체 파라미터 수로 나누어 계산한다. 희소성이 80%인 모델은 전체 파라미터 값의 80%가 0으로 설정된 상태를 의미한다. 그러나 이 비율이 모델 크기나 추론 시간의 감소 정도를 직접적으로 설명하는 것은 아니다. 실제 이점은 저장 형식, 희소 연산 지원, 가지치기 구조, 하드웨어 구현에 따라 달라진다.

가지치기 과정에서는 정확도 저하(Accuracy Degradation)를 지속적으로 확인해야 한다. 분류 모델은 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수를 사용하여 평가할 수 있다. 객체 탐지 모델은 평균 정밀도(Mean Average Precision)와 교집합 대비 합집합 비율(Intersection over Union)을 사용하며, 분할 모델은 평균 교집합 대비 합집합 비율(Mean Intersection over Union)과 Dice 점수를 사용할 수 있다. 이러한 작업별 측정 지표는 가지치기가 대상 시각 인식 작업에 중요한 파라미터를 제거했는지 확인하는 데 도움을 준다.

산업 검사(Industrial Inspection)에서는 작은 결함과 비정상적인 시각적 패턴에 대한 민감도를 유지하는 것이 중요하다. 모델은 전체 정확도가 높게 유지되더라도 드물지만 운영상 중요한 결함을 인식하는 능력이 저하될 수 있다. 따라서 평가는 대표적인 결함 유형, 어려운 시각적 조건, 관련 하위 그룹의 성능을 포함해야 한다. 압축 과정에서 생산 공정에 필요한 신뢰성이 저하되어서는 안 된다.

로보틱스와 물리적 AI(Physical AI)에서는 가지치기를 통해 엣지 장치에서 실행되는 시각적 지각 모델의 연산 부담을 줄일 수 있다. 자율 로봇은 객체 탐지, 위치 추정, 지도 작성, 추적, 내비게이션에 컴퓨팅 자원을 공유하는 경우가 많다. 개별 CNN 구성 요소의 연산 비용을 줄이면 다른 지각 및 제어 기능에 추가적인 연산 용량을 제공할 수 있다. 그러나 실시간 지연 시간과 최악의 응답 시간(Worst-Case Response Time)은 반드시 운영 요구사항을 충족해야 한다.

실용적인 가지치기 워크플로(Pruning Workflow)는 학습이 완료된 기준 모델(Baseline Model)과 재현 가능한 평가 환경에서 시작한다. 원본 모델의 파라미터 수, 저장 크기, FLOPs, 지연 시간, 메모리 소비, 예측 성능을 기록해야 한다. 이후 대상 하드웨어와 압축 목표에 따라 가지치기 전략을 선택한다. 가지치기를 수행한 후에는 모델을 미세 조정하고 평가한 다음 배포를 위해 내보내기(Export)를 수행한다.

가장 적절한 절충점을 찾기 위해 서로 다른 희소성 수준이나 구조적 구성을 사용하여 가지치기 과정을 반복해야 한다. 희소성이 50%인 모델은 원래 정확도를 거의 그대로 유지할 수 있지만, 희소성이 90%인 모델은 상당한 성능 저하를 경험할 수 있다. 이러한 관계는 반드시 선형적이지 않으며, 동일한 가지치기 비율에도 계층마다 서로 다른 반응을 보일 수 있다. 따라서 적절한 운영 지점을 찾기 위해서는 통제된 실험(Controlled Experiments)이 필수적이다.

가지치기 전략을 비교할 때 재현성(Reproducibility)도 중요하다. 가능한 경우 실험은 일관된 난수 시드(Random Seeds), 데이터셋 분할(Dataset Splits), 전처리 설정(Preprocessing Configurations), 최적화 설정(Optimization Settings), 평가 절차(Evaluation Procedures)를 사용해야 한다. 가지치기 마스크(Pruning Masks), 선택된 임계값, 제거된 채널, 미세 조정 설정을 기록해야 한다. 이러한 기록은 압축 결정이 최종 모델에 어떤 영향을 미쳤는지 엔지니어가 이해할 수 있도록 한다.

배포 검증(Deployment Validation)을 통해 모델을 내보낸 후에도 가지치기의 이점이 유지되는지 확인해야 한다. 학습 프레임워크에서 모델을 희소 모델로 인식하더라도 프레임워크가 0으로 설정된 가중치를 밀집 표현으로 유지할 수 있다. 마찬가지로 추론 엔진이 가지치기 과정에서 생성된 특정 희소 연산 패턴을 지원하지 않을 수도 있다. 따라서 내보낸 모델은 실제 배포 런타임과 대상 하드웨어를 사용하여 벤치마킹해야 한다.

궁극적으로 가지치기와 희소성은 신경망의 중복성을 줄이기 위한 체계적인 접근 방식을 제공한다. 중요도가 낮은 가중치나 구조적 구성 요소를 제거함으로써 엔지니어는 시각적 인식에 필요한 핵심 정보를 유지하면서 더욱 간결한 CNN 아키텍처를 구축할 수 있다. 그러나 효과적인 압축은 단순히 0인 파라미터의 비율을 높이는 것만으로 달성되지 않는다. 적절한 가지치기 기준, 미세 조정, 하드웨어 인식형 표현(Hardware-Aware Representation), 엄격한 평가가 함께 필요하다. 양자화, 지식 증류, 최적화된 추론 엔진과 결합될 때 가지치기는 효율적인 CNN 엔지니어링과 실용적인 엣지 AI 배포(Edge AI Deployment)를 구성하는 중요한 기술이 된다.

## 13.04 Quantization INT8 FP16 [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Quantization is one of the most important techniques for improving the computational and memory efficiency of Convolutional Neural Networks (CNNs). Modern neural networks frequently use 32-bit floating-point representations for weights and activations, providing sufficient numerical precision for training and inference. However, maintaining this precision during deployment can introduce unnecessary memory consumption, computational overhead, and power requirements. Quantization addresses these limitations by representing neural network values with lower numerical precision while attempting to preserve predictive accuracy.

The fundamental principle of quantization is to map values from a high-precision numerical representation into a lower-precision representation. Instead of storing every weight and activation using 32-bit floating-point values, a model can use 16-bit floating-point or 8-bit integer representations. This reduces the number of bits required to represent numerical information and can improve inference efficiency on hardware designed to accelerate lower-precision operations.

Floating-point precision and integer precision represent two important approaches to quantization. FP16 uses 16-bit floating-point numbers, while INT8 uses 8-bit integer values. Both reduce the memory requirements compared with FP32, but they represent numerical information differently. FP16 preserves a floating-point representation with a smaller exponent and mantissa, whereas INT8 uses a discrete integer range and requires a scaling mechanism to represent the original numerical values.

FP32 is commonly used as the reference precision for neural network training and numerical evaluation. A standard FP32 value occupies 32 bits, consisting of one sign bit, eight exponent bits, and 23 fraction bits. This representation supports a wide dynamic range and relatively high numerical precision. However, storing and processing FP32 values can consume substantial memory bandwidth and computational resources, especially when neural networks contain millions of parameters and large intermediate activation tensors.

FP16 reduces the representation size by half compared with FP32. It uses one sign bit, five exponent bits, and ten fraction bits. This smaller representation reduces model storage requirements and the memory occupied by intermediate tensors. Modern GPUs and AI accelerators frequently provide specialized execution units for FP16 operations, allowing compatible neural networks to achieve higher computational throughput than equivalent FP32 implementations.

The main advantage of FP16 is that it maintains the numerical behavior of floating-point computation more closely than integer quantization. Floating-point values can represent both very small and very large magnitudes, making FP16 suitable for many neural network operations. However, its reduced exponent range and mantissa precision can introduce numerical errors, particularly when values have extremely small magnitudes or large dynamic ranges.

Mixed precision is a widely used strategy for exploiting the benefits of FP16 while maintaining numerical stability. Instead of converting every operation to FP16, a training or inference pipeline uses different numerical precisions according to the requirements of individual operations. Computationally intensive operations may use FP16, while sensitive operations may retain FP32. This approach can reduce memory consumption and improve performance without unnecessarily sacrificing numerical accuracy.

Automatic mixed precision tools can select suitable numerical formats during execution. In PyTorch, automatic mixed precision commonly uses autocast and, when necessary during training, gradient scaling. Autocast determines which operations can safely use lower precision, while gradient scaling helps prevent numerical underflow during FP16 training. These mechanisms make mixed-precision execution easier to integrate into existing deep learning workflows.

INT8 quantization represents numerical values using signed 8-bit integers. A signed INT8 value typically ranges from -128 to 127, providing 256 possible integer levels. Compared with FP32, INT8 requires only one quarter of the storage per value. This can significantly reduce the memory requirements of model weights and activations, particularly in large CNN architectures and embedded inference systems.

Unlike FP16, INT8 cannot directly represent arbitrary floating-point values. Quantization therefore requires a mapping between the original floating-point domain and a discrete integer domain. This mapping generally uses a scale factor and a zero-point. The scale determines the numerical interval represented by each integer step, while the zero-point identifies the integer value corresponding to real numerical zero.

A commonly used affine quantization relationship can be expressed as \\\\(q=\\operatorname{round}(x/s)+z\\\\), where \\\\(x\\\\) is the original floating-point value, \\\\(s\\\\) is the scale factor, \\\\(z\\\\) is the zero-point, and \\\\(q\\\\) is the resulting quantized integer. The corresponding dequantization operation is \\\\(x \\approx s(q-z)\\\\). These equations provide a practical mechanism for representing floating-point values using limited integer precision.

The scale factor determines how much numerical information can be represented within the available integer range. A small scale provides finer numerical resolution but may cause large values to exceed the representable range. A large scale supports a wider numerical range but reduces precision for smaller values. Selecting an appropriate scale is therefore essential for balancing quantization error and numerical coverage.

The zero-point allows asymmetric quantization to represent numerical ranges that are not centered around zero. For example, activation values following a ReLU operation are generally nonnegative. An asymmetric representation can use the available integer range more effectively for such distributions. Symmetric quantization, by contrast, generally uses a zero-point of zero and is frequently applied to weights because it simplifies certain computational operations.

Per-tensor quantization applies a single scale and zero-point to an entire tensor. This approach is relatively simple and introduces limited quantization metadata. However, it may be inefficient when different channels have substantially different numerical distributions. A single scale must accommodate the entire tensor, potentially reducing the effective precision available for some channels.

Per-channel quantization assigns separate quantization parameters to individual channels, particularly for convolutional weights. Different filters may learn numerical values with different distributions and ranges. Using an independent scale for each output channel can preserve more useful information than applying one global scale to the entire weight tensor. This technique is especially valuable in CNNs because convolutional filters frequently exhibit different weight distributions.

Weight quantization and activation quantization should also be considered separately. Model weights are fixed after training and can be analyzed to determine appropriate quantization parameters. Activations depend on the input data and intermediate network operations, so their numerical distributions may vary across datasets and operating conditions. Activation quantization therefore requires representative calibration data or suitable dynamic range estimation.

Post-training quantization (PTQ) converts an already trained floating-point model into a lower-precision representation without requiring a complete training process. This approach is attractive because it reduces the additional training resources and engineering effort required for deployment. PTQ can be particularly effective when the original model has sufficient numerical robustness and the selected quantization format is well supported by the target hardware.

Static post-training quantization uses calibration data to estimate the numerical ranges of intermediate activations. During calibration, representative inputs are passed through the model, and activation statistics are collected. These statistics are used to determine appropriate scales and zero-points for the quantized operations. Once calibration is complete, the model can execute using predetermined quantization parameters.

Calibration dataset selection is important because the observed activation distributions influence quantization quality. If calibration images do not represent the actual deployment environment, the estimated numerical ranges may be inappropriate. For example, an industrial inspection model calibrated only on clean images may encounter different activation distributions when deployed under changing illumination, object orientation, or background conditions.

Dynamic quantization determines certain quantization parameters during inference rather than fixing all activation ranges in advance. In many implementations, weights are quantized during model preparation, while activation quantization parameters are calculated dynamically for each input or execution context. This approach can simplify deployment for supported operators, although the additional runtime calculations may reduce some of the expected performance benefits.

Quantization-aware training (QAT) incorporates quantization effects into the training process. Instead of training a model entirely in FP32 and applying quantization only after training, QAT simulates the numerical effects of lower-precision operations during forward propagation. The model can then adapt its parameters to the expected quantization errors, often improving accuracy compared with direct post-training quantization.

A common QAT approach uses fake quantization operations. These operations simulate the rounding and clipping behavior of quantization while retaining floating-point values for gradient computation. During training, the network learns to produce representations that remain effective under the simulated numerical constraints. After training, the model can be converted into an actual quantized representation supported by the deployment runtime.

The choice between PTQ and QAT depends on model sensitivity, deployment constraints, and available training resources. PTQ is generally simpler and faster because it does not require extensive retraining. QAT may provide better accuracy for models that are highly sensitive to quantization, but it requires additional training time, suitable data, and a compatible quantization workflow. Both methods should be evaluated using the same deployment-oriented performance criteria.

Quantization can introduce several types of numerical error. Rounding error occurs when a floating-point value is mapped to the nearest available integer representation. Clipping error occurs when values exceed the representable range and are restricted to the minimum or maximum quantized value. These errors can accumulate across multiple layers, potentially affecting feature extraction and final predictions.

The effect of quantization is not necessarily uniform throughout a network. Some layers may tolerate reduced precision with almost no measurable accuracy degradation, while others may be highly sensitive to numerical changes. Early feature extraction layers, normalization operations, residual connections, and classification heads may respond differently depending on the architecture. Layer-wise evaluation can identify operations that require higher precision or specialized quantization parameters.

Quantization also interacts with activation functions and normalization layers. ReLU restricts negative activation values to zero, often producing nonnegative distributions that can be efficiently represented using unsigned or asymmetric integer formats. Batch normalization modifies the numerical distribution of activations and is frequently folded into adjacent convolutional operations during inference optimization. Such transformations can simplify execution but also change the weight and activation ranges used for quantization.

Operator fusion is another important optimization associated with quantized inference. Convolution, normalization, and activation operations can sometimes be combined into a single optimized execution unit. This reduces intermediate memory transfers and kernel launch overhead. Quantized inference engines frequently use fused operators to improve execution efficiency while minimizing unnecessary conversion between numerical formats.

FP16 and INT8 provide different performance characteristics depending on the target hardware. FP16 is widely supported by modern GPUs and offers a relatively straightforward transition from FP32 computation. INT8 can provide greater reductions in storage requirements and potentially higher throughput on hardware with dedicated integer acceleration. However, actual performance depends on the availability and quality of optimized operators, memory architecture, and execution software.

NVIDIA GPUs provide specialized hardware support for lower-precision operations through Tensor Cores on compatible architectures. FP16 and supported integer operations can achieve high computational throughput when models are correctly optimized. TensorRT can use precision optimization, operator fusion, and kernel selection to accelerate compatible models. However, not every operation necessarily executes in the requested precision, and some operators may require higher-precision computation for numerical stability or implementation compatibility.

Edge computing platforms benefit significantly from reduced-precision inference because memory and power resources are often limited. Jetson devices, embedded GPUs, mobile processors, and dedicated neural processing units may provide hardware acceleration for FP16 or INT8. Choosing the appropriate numerical format can improve inference efficiency while reducing the energy required for continuous visual perception.

For robotic systems, quantization can help allocate computing resources more effectively across multiple perception and control functions. A robot may execute object detection, semantic segmentation, depth estimation, localization, and tracking simultaneously. Reducing the computational and memory requirements of individual CNN models can create additional capacity for other system functions. However, quantized models must retain sufficient accuracy for safety-related perception and decision-making.

In industrial computer vision, quantization can support high-throughput inspection systems operating continuously. Multiple cameras may generate image streams that require real-time detection and classification. Reduced-precision models can lower the computational cost of processing these streams and make deployment on smaller industrial computers more practical. Calibration data should represent actual production conditions to avoid unexpected accuracy degradation.

Quantization should be evaluated through a combination of model-level and system-level measurements. Model size indicates the storage reduction achieved, while parameter precision describes the numerical representation. FLOPs or integer operation counts estimate computational requirements, but actual inference latency and throughput must be measured on the target hardware. Peak memory usage, power consumption, thermal behavior, and task-specific accuracy are also important.

A useful comparison begins with an FP32 baseline model. The original model should be evaluated using a fixed dataset, input resolution, preprocessing configuration, and inference environment. FP16 and INT8 versions should then be generated and evaluated under equivalent conditions. Comparing accuracy, latency, throughput, memory consumption, and model file size provides a clear understanding of the practical benefits and limitations of each precision format.

Accuracy evaluation should consider more than a single aggregate metric. Classification tasks may use accuracy, precision, recall, and F1-score. Object detection requires mean Average Precision and class-specific evaluation, while segmentation may require mean Intersection over Union and Dice scores. For industrial applications, rare defect categories and difficult environmental conditions should receive particular attention because small numerical changes may affect their recognition.

Performance benchmarking must account for warm-up operations and asynchronous hardware execution. GPU inference measurements should include appropriate synchronization and repeated runs. The evaluation should distinguish model execution time from preprocessing, postprocessing, image transfer, and other pipeline operations. This distinction is necessary to determine whether quantization improves the complete application rather than only the neural network kernel execution.

Model export and runtime compatibility are essential parts of the quantization workflow. A model that performs correctly within its original training framework may require conversion before execution in ONNX Runtime, TensorRT, or another deployment engine. Supported operators, quantization formats, calibration methods, and hardware-specific execution requirements should be verified. The exported model must be tested using the actual deployment environment.

Quantization is particularly effective when combined with other model optimization techniques. Depthwise separable convolution reduces the number of operations, pruning removes unnecessary parameters, and quantization reduces the numerical precision required to represent the remaining values. Knowledge distillation can further improve the predictive quality of compact models. These methods address different sources of computational overhead and can complement one another when carefully coordinated.

However, combining optimization techniques requires controlled experimentation. Aggressive pruning followed by INT8 quantization may introduce cumulative accuracy degradation. A model that performs well after pruning may become more sensitive to numerical errors during quantization. Therefore, each optimization stage should be evaluated independently before combining techniques, and the final model should be validated against the original FP32 baseline.

In practical CNN engineering, the best precision format is determined by the balance between numerical accuracy, hardware capabilities, latency requirements, and memory constraints. FP16 often provides a convenient compromise for GPU-based inference, while INT8 can be particularly attractive for embedded platforms and specialized AI accelerators. Neither format is universally superior, and the appropriate choice must be established through representative benchmarking.

Ultimately, quantization transforms neural network deployment from a purely floating-point computation process into a hardware-aware numerical optimization problem. By reducing the precision of weights and activations, it can significantly decrease storage requirements, memory bandwidth consumption, computational overhead, and energy usage. Understanding FP16, INT8, scale factors, zero-points, calibration, post-training quantization, and quantization-aware training provides the foundation for deploying efficient CNNs. When combined with appropriate hardware optimization and systematic accuracy validation, quantization becomes a critical technique for practical Edge AI and Physical AI systems.

양자화(Quantization)는 합성곱 신경망(Convolutional Neural Networks, CNNs)의 연산 및 메모리 효율성을 향상시키기 위한 가장 중요한 기법 중 하나이다. 최신 신경망은 일반적으로 가중치와 활성화를 표현하기 위해 32비트 부동소수점(FP32) 표현을 사용하며, 이는 학습과 추론에 충분한 수치 정밀도(Numerical Precision)를 제공한다. 그러나 배포 과정에서도 이러한 정밀도를 유지하면 불필요한 메모리 소비, 연산 오버헤드, 전력 요구량이 발생할 수 있다. 양자화는 예측 정확도를 최대한 유지하면서 신경망 값을 더 낮은 수치 정밀도로 표현함으로써 이러한 한계를 해결한다.

양자화의 기본 원리는 높은 정밀도의 수치 표현을 더 낮은 정밀도의 표현으로 매핑하는 것이다. 모든 가중치와 활성화를 32비트 부동소수점 값으로 저장하는 대신, 모델은 16비트 부동소수점 또는 8비트 정수 표현을 사용할 수 있다. 이를 통해 수치 정보를 표현하는 데 필요한 비트 수를 줄이고, 저정밀도 연산을 가속하도록 설계된 하드웨어에서 추론 효율성을 향상할 수 있다.

부동소수점 정밀도(Floating-Point Precision)와 정수 정밀도(Integer Precision)는 양자화를 위한 두 가지 중요한 접근 방식이다. FP16은 16비트 부동소수점 수를 사용하고, INT8은 8비트 정수 값을 사용한다. 두 방식 모두 FP32와 비교하여 메모리 요구량을 줄이지만 수치 정보를 표현하는 방식은 서로 다르다. FP16은 더 작은 지수부(Exponent)와 가수부(Mantissa)를 사용하는 부동소수점 표현을 유지하는 반면, INT8은 이산적인 정수 범위(Discrete Integer Range)를 사용하며 원래의 수치 값을 표현하기 위해 스케일링 메커니즘(Scaling Mechanism)이 필요하다.

FP32는 신경망 학습과 수치 평가를 위한 기준 정밀도(Reference Precision)로 일반적으로 사용된다. 표준 FP32 값은 32비트를 차지하며, 부호 비트(Sign Bit) 1개, 지수 비트(Exponent Bits) 8개, 소수부(Fraction Bits) 23개로 구성된다. 이러한 표현은 넓은 동적 범위(Dynamic Range)와 비교적 높은 수치 정밀도를 지원한다. 그러나 수백만 개의 파라미터와 대규모 중간 활성화 텐서를 포함하는 신경망에서는 FP32 값을 저장하고 처리하는 데 상당한 메모리 대역폭과 연산 자원이 필요할 수 있다.

FP16은 FP32와 비교하여 수치 표현 크기를 절반으로 줄인다. FP16은 부호 비트 1개, 지수 비트 5개, 소수부 10개를 사용한다. 이러한 작은 표현 크기는 모델 저장 요구량과 중간 텐서가 차지하는 메모리를 줄인다. 최신 GPU와 AI 가속기는 FP16 연산을 위한 특수 실행 장치(Specialized Execution Units)를 제공하는 경우가 많으며, 이를 통해 호환되는 신경망은 FP32 구현보다 더 높은 연산 처리량(Computational Throughput)을 달성할 수 있다.

FP16의 주요 장점은 정수 양자화(Integer Quantization)보다 부동소수점 연산의 수치적 동작을 더 가깝게 유지한다는 점이다. 부동소수점 값은 매우 작거나 매우 큰 크기의 값을 모두 표현할 수 있으므로 FP16은 다양한 신경망 연산에 적합하다. 그러나 지수 범위와 가수부 정밀도가 줄어들기 때문에 매우 작은 크기의 값이나 넓은 동적 범위를 가진 값에서는 수치 오차가 발생할 수 있다.

혼합 정밀도(Mixed Precision)는 수치적 안정성을 유지하면서 FP16의 장점을 활용하기 위해 널리 사용되는 전략이다. 모든 연산을 FP16으로 변환하는 대신, 학습 또는 추론 파이프라인은 개별 연산의 요구사항에 따라 서로 다른 수치 정밀도를 사용한다. 연산량이 많은 작업은 FP16을 사용할 수 있고, 수치적으로 민감한 작업은 FP32를 유지할 수 있다. 이러한 접근 방식은 수치 정확도를 불필요하게 희생하지 않으면서 메모리 소비를 줄이고 성능을 향상할 수 있다.

자동 혼합 정밀도(Automatic Mixed Precision) 도구는 실행 중 적절한 수치 형식을 선택할 수 있다. PyTorch에서는 일반적으로 autocast를 사용하며, 필요한 경우 학습 과정에서 기울기 스케일링(Gradient Scaling)을 함께 사용한다. Autocast는 어떤 연산이 낮은 정밀도를 안전하게 사용할 수 있는지 결정하고, 기울기 스케일링은 FP16 학습 과정에서 수치적 언더플로(Numerical Underflow)를 방지하는 데 도움을 준다. 이러한 메커니즘은 기존 딥러닝 워크플로에 혼합 정밀도 실행을 쉽게 통합할 수 있도록 한다.

INT8 양자화(INT8 Quantization)는 부호가 있는 8비트 정수를 사용하여 수치 값을 표현한다. 부호 있는 INT8 값은 일반적으로 -128부터 127까지의 범위를 가지며, 총 256개의 정수 수준을 제공한다. FP32와 비교하면 각 값의 저장 공간이 4분의 1에 불과하다. 이러한 특성은 대규모 CNN 아키텍처와 임베디드 추론 시스템에서 가중치와 활성화의 메모리 요구량을 상당히 줄일 수 있다.

FP16과 달리 INT8은 임의의 부동소수점 값을 직접 표현할 수 없다. 따라서 양자화 과정에서는 원래의 부동소수점 영역과 이산적인 정수 영역 사이의 매핑이 필요하다. 이러한 매핑은 일반적으로 스케일(Scale)과 제로 포인트(Zero-Point)를 사용한다. 스케일은 각 정수 단계가 표현하는 수치 간격을 결정하고, 제로 포인트는 실제 수치상의 0에 대응하는 정수 값을 지정한다.

일반적으로 사용되는 아핀 양자화(Affine Quantization) 관계는 \\\\(q=\\operatorname{round}(x/s)+z\\\\)로 표현할 수 있다. 여기서 \\\\(x\\\\)는 원래의 부동소수점 값, \\\\(s\\\\)는 스케일, \\\\(z\\\\)는 제로 포인트, \\\\(q\\\\)는 양자화된 정수 값을 의미한다. 이에 대응하는 역양자화(Dequantization) 연산은 \\\\(x \\approx s(q-z)\\\\)로 표현된다. 이러한 방정식은 제한된 정수 정밀도를 사용하여 부동소수점 값을 표현하기 위한 실용적인 메커니즘을 제공한다.

스케일 값은 사용 가능한 정수 범위 내에서 얼마나 많은 수치 정보를 표현할 수 있는지를 결정한다. 작은 스케일은 더 세밀한 수치 해상도를 제공하지만, 큰 값이 표현 가능한 범위를 초과하게 만들 수 있다. 큰 스케일은 더 넓은 수치 범위를 지원하지만 작은 값에 대한 정밀도를 낮춘다. 따라서 양자화 오차(Quantization Error)와 수치 범위(Numerical Coverage) 사이의 균형을 유지하기 위해 적절한 스케일을 선택하는 것이 중요하다.

제로 포인트는 비대칭 양자화(Asymmetric Quantization)를 통해 0을 중심으로 정렬되지 않은 수치 범위를 표현할 수 있도록 한다. 예를 들어 ReLU 연산 이후의 활성화 값은 일반적으로 음수가 아닌 값으로 구성된다. 비대칭 표현은 이러한 분포에 대해 사용 가능한 정수 범위를 더 효율적으로 활용할 수 있다. 반면 대칭 양자화(Symmetric Quantization)는 일반적으로 제로 포인트를 0으로 설정하며, 일부 연산을 단순화할 수 있기 때문에 가중치에 자주 적용된다.

텐서별 양자화(Per-Tensor Quantization)는 전체 텐서에 하나의 스케일과 제로 포인트를 적용한다. 이 접근 방식은 비교적 단순하고 양자화 메타데이터(Quantization Metadata)가 적게 필요하다. 그러나 서로 다른 채널의 수치 분포가 상당히 다를 경우 비효율적일 수 있다. 하나의 스케일이 전체 텐서의 범위를 수용해야 하므로 일부 채널에서 사용할 수 있는 실질적인 정밀도가 낮아질 수 있다.

채널별 양자화(Per-Channel Quantization)는 특히 합성곱 가중치에 대해 개별 채널마다 별도의 양자화 파라미터를 할당한다. 서로 다른 필터는 서로 다른 수치 분포와 범위의 가중치를 학습할 수 있다. 출력 채널마다 독립적인 스케일을 사용하면 전체 가중치 텐서에 하나의 전역 스케일을 적용하는 것보다 유용한 정보를 더 많이 보존할 수 있다. 이 기법은 합성곱 필터마다 가중치 분포가 서로 다른 경우가 많기 때문에 CNN에서 특히 중요하다.

가중치 양자화(Weight Quantization)와 활성화 양자화(Activation Quantization)는 별도로 고려해야 한다. 모델 가중치는 학습이 완료된 후 고정되므로 적절한 양자화 파라미터를 결정하기 위해 분석할 수 있다. 반면 활성화는 입력 데이터와 중간 네트워크 연산에 따라 달라지므로 데이터셋과 운영 조건에 따라 수치 분포가 변할 수 있다. 따라서 활성화 양자화에는 대표적인 보정 데이터(Calibration Data) 또는 적절한 동적 범위 추정(Dynamic Range Estimation)이 필요하다.

사후 학습 양자화(Post-Training Quantization, PTQ)는 이미 학습된 부동소수점 모델을 전체 학습 과정 없이 저정밀도 표현으로 변환한다. 이 접근 방식은 배포에 필요한 추가 학습 자원과 엔지니어링 작업을 줄일 수 있기 때문에 매력적이다. PTQ는 원본 모델이 충분한 수치적 안정성을 가지고 있고 대상 하드웨어가 선택된 양자화 형식을 잘 지원하는 경우 특히 효과적일 수 있다.

정적 사후 학습 양자화(Static Post-Training Quantization)는 보정 데이터를 사용하여 중간 활성화의 수치 범위를 추정한다. 보정 과정에서는 대표적인 입력 데이터를 모델에 통과시키고 활성화 통계(Activation Statistics)를 수집한다. 이러한 통계는 양자화된 연산에 적절한 스케일과 제로 포인트를 결정하는 데 사용된다. 보정이 완료되면 모델은 사전에 결정된 양자화 파라미터를 사용하여 실행할 수 있다.

보정 데이터셋(Calibration Dataset)의 선택은 관찰된 활성화 분포가 양자화 품질에 영향을 미치기 때문에 중요하다. 보정 이미지가 실제 배포 환경을 대표하지 못한다면 추정된 수치 범위가 적절하지 않을 수 있다. 예를 들어 깨끗한 이미지만으로 보정된 산업 검사 모델은 조명 변화, 물체 방향, 배경 조건이 달라지는 환경에 배포되었을 때 서로 다른 활성화 분포를 경험할 수 있다.

동적 양자화(Dynamic Quantization)는 모든 활성화 범위를 사전에 고정하는 대신 추론 과정에서 특정 양자화 파라미터를 결정한다. 많은 구현에서는 모델 준비 과정에서 가중치를 양자화하고, 활성화 양자화 파라미터는 각 입력 또는 실행 상황에 따라 동적으로 계산한다. 이 접근 방식은 지원되는 연산자에 대한 배포를 단순화할 수 있지만, 실행 중 추가적인 계산이 필요하므로 기대했던 성능 향상의 일부가 감소할 수 있다.

양자화 인식 학습(Quantization-Aware Training, QAT)은 학습 과정에 양자화 효과를 반영한다. 모델을 FP32로 완전히 학습한 후 학습이 끝난 시점에만 양자화를 적용하는 대신, QAT는 순전파(Forward Propagation) 과정에서 저정밀도 연산의 수치적 효과를 시뮬레이션한다. 이를 통해 모델은 예상되는 양자화 오차에 맞춰 파라미터를 조정할 수 있으며, 사후 학습 양자화와 비교하여 정확도를 향상할 수 있다.

일반적인 QAT 접근 방식은 가짜 양자화 연산(Fake Quantization Operations)을 사용한다. 이러한 연산은 기울기 계산을 위해 부동소수점 값을 유지하면서 양자화 과정의 반올림과 클리핑 동작을 시뮬레이션한다. 학습 과정에서 네트워크는 시뮬레이션된 수치 제약 조건에서도 효과적으로 유지되는 표현을 생성하도록 학습한다. 학습이 완료되면 모델은 배포 런타임에서 지원하는 실제 양자화 표현으로 변환할 수 있다.

PTQ와 QAT 중 어떤 방식을 선택할지는 모델의 민감도, 배포 제약 조건, 사용 가능한 학습 자원에 따라 달라진다. PTQ는 광범위한 재학습이 필요하지 않으므로 일반적으로 더 간단하고 빠르다. QAT는 양자화에 매우 민감한 모델에서 더 나은 정확도를 제공할 수 있지만, 추가 학습 시간과 적절한 데이터, 호환되는 양자화 워크플로가 필요하다. 두 방법 모두 실제 배포를 고려한 동일한 성능 평가 기준으로 검증해야 한다.

양자화는 여러 유형의 수치 오차를 발생시킬 수 있다. 반올림 오차(Rounding Error)는 부동소수점 값이 가장 가까운 정수 표현으로 매핑될 때 발생한다. 클리핑 오차(Clipping Error)는 값이 표현 가능한 범위를 초과하여 양자화된 최솟값이나 최댓값으로 제한될 때 발생한다. 이러한 오차는 여러 계층을 거치면서 누적될 수 있으며, 결과적으로 특징 추출과 최종 예측에 영향을 미칠 수 있다.

양자화의 영향은 네트워크 전체에서 균일하게 나타나지 않는다. 일부 계층은 정밀도가 낮아져도 측정 가능한 정확도 저하가 거의 없지만, 다른 계층은 수치 변화에 매우 민감할 수 있다. 초기 특징 추출 계층, 정규화 연산(Normalization Operations), 잔차 연결(Residual Connections), 분류 헤드(Classification Heads)는 아키텍처에 따라 서로 다르게 반응할 수 있다. 계층별 평가(Layer-wise Evaluation)를 통해 더 높은 정밀도나 특수한 양자화 파라미터가 필요한 연산을 식별할 수 있다.

양자화는 활성화 함수(Activation Functions) 및 정규화 계층(Normalization Layers)과도 상호작용한다. ReLU는 음수 활성화 값을 0으로 제한하므로 일반적으로 비음수 분포를 생성하며, 이러한 값은 부호 없는 정수 형식이나 비대칭 정수 형식으로 효율적으로 표현할 수 있다. 배치 정규화(Batch Normalization)는 활성화의 수치 분포를 변경하며, 추론 최적화 과정에서 인접한 합성곱 연산과 결합되는 경우가 많다. 이러한 변환은 실행을 단순화할 수 있지만 양자화에 사용되는 가중치와 활성화 범위도 변경할 수 있다.

연산자 융합(Operator Fusion)은 양자화 추론과 관련된 또 다른 중요한 최적화 기법이다. 합성곱, 정규화, 활성화 연산은 경우에 따라 하나의 최적화된 실행 단위로 결합할 수 있다. 이를 통해 중간 메모리 전송과 커널 실행 오버헤드(Kernel Launch Overhead)를 줄일 수 있다. 양자화 추론 엔진은 일반적으로 불필요한 수치 형식 변환을 최소화하면서 실행 효율성을 높이기 위해 융합 연산자(Fused Operators)를 사용한다.

FP16과 INT8은 대상 하드웨어에 따라 서로 다른 성능 특성을 제공한다. FP16은 최신 GPU에서 폭넓게 지원되며 FP32 연산에서 비교적 쉽게 전환할 수 있다. INT8은 저장 공간을 더 크게 줄일 수 있으며 전용 정수 연산 가속 기능을 갖춘 하드웨어에서 더 높은 처리량을 제공할 수 있다. 그러나 실제 성능은 최적화된 연산자의 가용성 및 품질, 메모리 아키텍처, 실행 소프트웨어에 따라 달라진다.

NVIDIA GPU는 호환되는 아키텍처에서 Tensor Core를 통해 저정밀도 연산을 위한 특수 하드웨어 지원 기능을 제공한다. FP16 및 지원되는 정수 연산은 모델이 올바르게 최적화되었을 때 높은 연산 처리량을 달성할 수 있다. TensorRT는 호환되는 모델을 가속하기 위해 정밀도 최적화(Precision Optimization), 연산자 융합, 커널 선택(Kernel Selection)을 활용할 수 있다. 그러나 모든 연산이 요청된 정밀도로 실행되는 것은 아니며, 일부 연산자는 수치적 안정성이나 구현 호환성을 위해 더 높은 정밀도의 계산이 필요할 수 있다.

엣지 컴퓨팅 플랫폼(Edge Computing Platforms)은 메모리와 전력 자원이 제한되는 경우가 많으므로 저정밀도 추론을 통해 상당한 이점을 얻을 수 있다. Jetson 장치, 임베디드 GPU, 모바일 프로세서, 전용 신경망 처리 장치(Neural Processing Units)는 FP16 또는 INT8에 대한 하드웨어 가속을 제공할 수 있다. 적절한 수치 형식을 선택하면 지속적인 시각적 지각에 필요한 에너지를 줄이면서 추론 효율성을 향상할 수 있다.

로봇 시스템에서 양자화는 여러 지각 및 제어 기능에 컴퓨팅 자원을 더 효율적으로 할당하는 데 도움을 줄 수 있다. 로봇은 객체 탐지, 의미론적 분할(Semantic Segmentation), 깊이 추정(Depth Estimation), 위치 추정(Localization), 추적(Tracking)을 동시에 수행할 수 있다. 개별 CNN 모델의 연산 및 메모리 요구량을 줄이면 다른 시스템 기능을 위한 추가적인 연산 용량을 확보할 수 있다. 그러나 양자화된 모델은 안전과 관련된 지각 및 의사결정에 필요한 충분한 정확도를 유지해야 한다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 양자화는 지속적으로 작동하는 고처리량 검사 시스템(High-Throughput Inspection Systems)을 지원할 수 있다. 여러 카메라에서 실시간 탐지와 분류가 필요한 이미지 스트림이 생성될 수 있다. 저정밀도 모델은 이러한 스트림을 처리하는 연산 비용을 줄이고 더 작은 산업용 컴퓨터에서도 배포를 실용적으로 만들 수 있다. 예상하지 못한 정확도 저하를 방지하려면 보정 데이터가 실제 생산 조건을 충분히 반영해야 한다.

양자화는 모델 수준과 시스템 수준의 측정 지표를 조합하여 평가해야 한다. 모델 크기는 저장 공간 감소 정도를 나타내고, 파라미터 정밀도는 수치 표현 방식을 설명한다. FLOPs 또는 정수 연산 횟수(Integer Operation Counts)는 연산 요구량을 추정하지만, 실제 추론 지연 시간과 처리량은 대상 하드웨어에서 측정해야 한다. 최대 메모리 사용량, 전력 소비, 열적 동작(Thermal Behavior), 작업별 정확도도 중요한 평가 요소이다.

유용한 비교는 FP32 기준 모델(Baseline Model)에서 시작한다. 원본 모델은 고정된 데이터셋, 입력 해상도, 전처리 설정, 추론 환경을 사용하여 평가해야 한다. 이후 FP16 및 INT8 버전을 생성하고 동등한 조건에서 평가해야 한다. 정확도, 지연 시간, 처리량, 메모리 소비, 모델 파일 크기를 비교하면 각 정밀도 형식의 실질적인 이점과 한계를 명확하게 이해할 수 있다.

정확도 평가는 하나의 종합 지표에만 의존해서는 안 된다. 분류 작업은 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수를 사용할 수 있다. 객체 탐지는 평균 정밀도(Mean Average Precision)와 클래스별 평가(Class-Specific Evaluation)가 필요하며, 분할 작업은 평균 교집합 대비 합집합 비율(Mean Intersection over Union)과 Dice 점수를 사용할 수 있다. 산업 응용에서는 작은 수치 변화가 인식 성능에 영향을 미칠 수 있으므로 희귀한 결함 범주와 까다로운 환경 조건에 특별한 주의를 기울여야 한다.

성능 벤치마킹(Performance Benchmarking)은 워밍업 작업(Warm-up Operations)과 비동기 하드웨어 실행(Asynchronous Hardware Execution)을 고려해야 한다. GPU 추론 측정에는 적절한 동기화와 반복 실행이 포함되어야 한다. 또한 모델 실행 시간과 전처리, 후처리, 이미지 전송 및 기타 파이프라인 작업을 구분해야 한다. 이러한 구분은 양자화가 신경망 커널 실행뿐만 아니라 전체 응용 시스템을 실제로 개선하는지 판단하는 데 필요하다.

모델 내보내기(Model Export)와 런타임 호환성(Runtime Compatibility)은 양자화 워크플로의 필수적인 부분이다. 원래의 학습 프레임워크에서는 올바르게 작동하는 모델이라도 ONNX Runtime, TensorRT 또는 다른 배포 엔진에서 실행하려면 변환이 필요할 수 있다. 지원되는 연산자, 양자화 형식, 보정 방법, 하드웨어별 실행 요구사항을 확인해야 한다. 내보낸 모델은 실제 배포 환경에서 테스트해야 한다.

양자화는 다른 모델 최적화 기법과 결합할 때 특히 효과적이다. 깊이별 분리 합성곱(Depthwise Separable Convolution)은 연산 횟수를 줄이고, 가지치기(Pruning)는 불필요한 파라미터를 제거하며, 양자화는 남아 있는 값을 표현하는 데 필요한 수치 정밀도를 낮춘다. 지식 증류(Knowledge Distillation)는 소형 모델의 예측 품질을 추가로 향상할 수 있다. 이러한 기법은 서로 다른 연산 오버헤드의 원인을 해결하며, 신중하게 조정하면 상호 보완적으로 활용할 수 있다.

그러나 여러 최적화 기법을 결합할 때는 통제된 실험(Controlled Experiment)이 필요하다. 공격적인 가지치기 이후 INT8 양자화를 적용하면 정확도 저하가 누적될 수 있다. 가지치기 이후에는 우수한 성능을 보였던 모델이라도 양자화 과정에서 수치 오차에 더 민감해질 수 있다. 따라서 여러 기법을 결합하기 전에 각 최적화 단계를 독립적으로 평가해야 하며, 최종 모델은 원본 FP32 기준 모델과 비교하여 검증해야 한다.

실제 CNN 엔지니어링에서 최적의 정밀도 형식은 수치 정확도, 하드웨어 기능, 지연 시간 요구사항, 메모리 제약 사이의 균형에 따라 결정된다. FP16은 GPU 기반 추론에서 편리한 절충안을 제공하는 경우가 많으며, INT8은 임베디드 플랫폼과 특수 AI 가속기에서 특히 매력적인 선택이 될 수 있다. 어느 형식도 모든 환경에서 절대적으로 우수한 것은 아니며, 적절한 선택은 대표성 있는 벤치마킹을 통해 결정해야 한다.

궁극적으로 양자화는 신경망 배포를 순수한 부동소수점 연산 과정에서 하드웨어 인식형 수치 최적화 문제(Hardware-Aware Numerical Optimization Problem)로 전환한다. 가중치와 활성화의 정밀도를 낮춤으로써 저장 공간 요구량, 메모리 대역폭 소비, 연산 오버헤드, 에너지 사용량을 상당히 줄일 수 있다. FP16, INT8, 스케일, 제로 포인트, 보정(Calibration), 사후 학습 양자화, 양자화 인식 학습에 대한 이해는 효율적인 CNN 배포를 위한 기반을 제공한다. 적절한 하드웨어 최적화 및 체계적인 정확도 검증과 결합될 때 양자화는 실용적인 엣지 AI(Edge AI)와 물리적 AI(Physical AI) 시스템을 구현하기 위한 핵심 기술이 된다.

## 13.05 ONNX and TensorRT Workflow [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

ONNX and TensorRT are important technologies for deploying trained deep learning models in optimized inference environments. During model development, frameworks such as PyTorch and TensorFlow provide flexible tools for designing architectures, training networks, evaluating performance, and managing experiments. However, the execution environment used during development is not always suitable for production deployment. Different hardware platforms, software dependencies, and computational requirements may require models to be converted into standardized formats and optimized execution engines.

The Open Neural Network Exchange (ONNX) provides an open format for representing machine learning models across different frameworks and deployment environments. It defines a standardized computational graph that describes model operations, tensors, parameters, and data dependencies. This allows a model developed in one framework to be transferred to another environment without requiring the original training framework to remain installed during inference.

The primary objective of ONNX is interoperability. A neural network developed using PyTorch can be exported into ONNX and subsequently executed using compatible inference engines. Similarly, models developed in TensorFlow or other supported frameworks can be converted into ONNX representations. This separation between model development and model execution makes deployment more flexible and simplifies integration into heterogeneous computing systems.

An ONNX model consists of a computational graph containing nodes, edges, initializers, and input and output definitions. Nodes represent mathematical operations such as convolution, matrix multiplication, normalization, activation, and pooling. Edges represent the tensors transferred between operations. Initializers store constant values, including trained weights and biases. Together, these elements describe how input data is transformed into model predictions.

The ONNX format uses operators with defined input, output, attribute, and type specifications. Operator sets, commonly called opsets, identify versions of the supported operator definitions. Different ONNX runtime environments may support different opset versions, so compatibility must be considered during export. Selecting an appropriate opset helps prevent conversion problems caused by unsupported or differently implemented operations.

The model export process begins with a trained model in its original development framework. Before export, the model should be evaluated and placed in the appropriate inference mode. In PyTorch, this generally involves calling \`model.eval()\` to disable training-specific behavior such as dropout and to ensure batch normalization uses its learned running statistics. The model should also be tested with representative input tensors to confirm that its output behavior is stable.

During PyTorch ONNX export, the model is executed using example inputs to capture the computational operations required for inference. The export process records the resulting graph and its parameters in the ONNX representation. Input and output tensor names, dimensions, data types, and dynamic dimension definitions should be selected carefully. Incorrect input specifications can cause runtime errors even when the exported computational graph is otherwise valid.

A fixed input shape is often appropriate for applications with predictable image dimensions and batch sizes. However, some deployment environments require dynamic input dimensions. For example, an image-processing service may receive different image sizes or process variable batch sizes. Dynamic axes can be specified during export so that selected tensor dimensions are not restricted to a single fixed value. Nevertheless, dynamic shapes may introduce additional optimization constraints for some inference engines.

The ONNX export process should preserve the intended numerical behavior of the original model. Operations that are unsupported or represented differently in the target opset may require alternative implementations. Custom layers, specialized activation functions, complex control-flow operations, and framework-specific operators deserve particular attention. Export success alone does not guarantee that the resulting model produces equivalent predictions.

ONNX validation is therefore an essential stage of the workflow. The exported model can be loaded using ONNX Runtime and executed with the same representative inputs used to evaluate the original model. The resulting predictions should be compared against those produced by PyTorch or the original framework. Numerical differences may occur because of floating-point implementation details, operator substitutions, or execution precision, but significant discrepancies should be investigated before deployment.

ONNX Runtime provides a cross-platform inference engine for executing ONNX models. It supports multiple execution providers, allowing the same model to run on different hardware backends. Depending on the installed environment, execution providers may include CPU, CUDA, TensorRT, and other specialized acceleration platforms. This architecture separates the model representation from the underlying hardware execution implementation.

The execution provider determines where model operations are executed. A CPU execution provider uses the processor for inference, while CUDA execution can utilize compatible NVIDIA GPUs. TensorRT execution can apply NVIDIA-specific optimizations to improve GPU inference performance. Some providers may execute only supported operators, while unsupported operations can be assigned to another provider when fallback execution is configured.

TensorRT is NVIDIA\'s high-performance deep learning inference SDK. It is designed to optimize and execute trained neural networks on NVIDIA GPUs. TensorRT analyzes the model computational graph and applies hardware-aware optimization techniques to improve execution efficiency. These techniques include layer fusion, kernel selection, precision optimization, memory planning, and elimination of redundant operations.

The relationship between ONNX and TensorRT is particularly important in NVIDIA-based deployment environments. ONNX provides a standardized representation of the trained model, while TensorRT converts that representation into an optimized inference engine. This separation allows engineers to maintain a portable model artifact while generating hardware-specific execution engines for individual GPU platforms.

The TensorRT optimization workflow generally begins by parsing an ONNX model. The TensorRT parser reads the computational graph, checks whether the required operators are supported, and translates compatible operations into TensorRT\'s internal representation. The builder then analyzes the graph and selects optimized execution strategies based on the target GPU, input dimensions, precision settings, and available memory.

TensorRT optimization can combine multiple operations into a single execution kernel. This process is known as layer fusion. For example, convolution, batch normalization, and activation operations can sometimes be combined into a fused operation. Fusion reduces intermediate memory transfers and kernel launch overhead, improving execution efficiency. The available fusion opportunities depend on the network structure, operator compatibility, and selected precision.

Kernel selection is another important optimization mechanism. A single mathematical operation may have multiple possible GPU implementations. TensorRT evaluates candidate kernels and selects configurations that are expected to perform efficiently on the target hardware. Different convolution algorithms may have different performance characteristics depending on tensor dimensions, channel counts, kernel sizes, and memory availability.

TensorRT also performs memory planning to manage intermediate tensors during inference. Neural networks generate many temporary activation tensors as information flows through the computational graph. These tensors do not necessarily need to remain in memory for the entire execution process. TensorRT can analyze their lifetimes and reuse memory regions when intermediate values are no longer required, reducing peak memory consumption.

Precision optimization is another major feature of TensorRT. It supports FP32, FP16, and, on compatible hardware and configurations, INT8 execution. FP16 reduces the memory requirements and computational cost of floating-point operations compared with FP32. INT8 can provide further reductions in memory bandwidth and computational requirements when the model and hardware support efficient integer execution.

FP16 optimization is generally straightforward when the target GPU provides suitable hardware acceleration. TensorRT can select FP16 kernels for supported operations and retain higher precision where necessary. This mixed-precision execution allows the engine to balance numerical accuracy and computational efficiency. However, the final inference results must still be compared against the original FP32 model to confirm that the numerical differences are acceptable.

INT8 optimization typically requires additional calibration or quantization information. During calibration, representative input data is passed through the model to estimate the dynamic ranges of intermediate activations. TensorRT uses these ranges to determine quantization parameters for supported operations. The calibration dataset should reflect the actual deployment environment because inaccurate activation ranges can cause clipping and reduce prediction accuracy.

Calibration data should include representative lighting conditions, object appearances, backgrounds, orientations, and other variations expected during operation. For industrial inspection, the dataset should cover normal production conditions as well as relevant defect patterns. For mobile robots, it should reflect changes in illumination, scene composition, camera movement, and environmental conditions. Representative calibration is essential for maintaining reliable INT8 inference.

TensorRT can also work with quantization-aware training models when supported quantization information is preserved during export. In this approach, quantization effects are incorporated during training so that the network can adapt to reduced numerical precision. The resulting model may achieve better accuracy than direct post-training quantization, particularly when the network is sensitive to INT8 numerical errors.

An important component of TensorRT deployment is the optimization profile for dynamic input shapes. When a model accepts variable dimensions, TensorRT may require minimum, optimum, and maximum input shapes. The minimum shape defines the smallest supported input, the optimum shape represents the configuration targeted for performance optimization, and the maximum shape defines the upper boundary. These profiles allow the engine to support controlled dynamic workloads.

The selection of optimization profiles influences both performance and memory requirements. A profile covering a very wide range of input dimensions may reduce optimization opportunities or increase memory requirements. Conversely, a narrow profile may provide better performance but restrict the range of supported inputs. Profiles should therefore be designed around realistic application requirements rather than arbitrary maximum dimensions.

TensorRT engines are generated for specific hardware and software environments. An engine optimized for one GPU architecture may not be directly portable to another GPU with different capabilities. The TensorRT version, CUDA environment, GPU architecture, precision configuration, and optimization profiles can all influence engine compatibility. Production deployment should therefore record these dependencies and rebuild engines when necessary.

The distinction between an ONNX model and a TensorRT engine is important. ONNX is a relatively portable model representation, whereas a TensorRT engine is an optimized execution artifact. The ONNX file can serve as the source for generating engines on different compatible platforms. The TensorRT engine is generally intended for execution within a specific supported environment and may require regeneration when hardware or software configurations change.

A practical deployment workflow should include reproducible export, validation, optimization, and benchmarking stages. The original trained model should be preserved as the reference artifact. The exported ONNX model should be validated independently, and the TensorRT engine should be generated using documented settings. Input shapes, precision modes, calibration datasets, software versions, and hardware configurations should be recorded for future reproduction.

Performance evaluation must distinguish model execution time from complete application latency. TensorRT may significantly reduce the time required for neural network inference, but an actual computer vision pipeline also includes image acquisition, preprocessing, memory transfer, postprocessing, and result communication. These operations may become the dominant bottleneck after neural network execution has been optimized.

For real-time object detection, preprocessing may include image resizing, normalization, color conversion, and tensor preparation. Postprocessing may include confidence filtering, non-maximum suppression, bounding-box conversion, and object tracking integration. If these operations are performed on the CPU while inference runs on the GPU, additional memory transfers and synchronization may increase total latency. Efficient deployment should therefore optimize the complete pipeline.

Benchmarking should include warm-up iterations before collecting performance measurements. Initial inference calls may involve memory allocation, runtime initialization, kernel selection, and other setup operations. These activities can make early measurements unrepresentative of steady-state performance. Repeated measurements under stable conditions provide more reliable estimates of average latency and throughput.

Latency distribution is also important for real-time applications. Average inference time alone does not reveal occasional execution delays. Measurements such as P50, P95, and P99 latency provide additional information about response-time consistency. In autonomous robots and industrial inspection systems, predictable worst-case behavior may be more important than achieving the lowest possible average latency.

Memory consumption should be evaluated alongside inference speed. TensorRT engines require memory for model parameters, intermediate activations, execution contexts, input and output buffers, and runtime resources. Multiple concurrent inference streams may require additional memory. Deployment planning should account for the total memory consumed by the complete application rather than considering only the serialized engine size.

Asynchronous execution can improve GPU utilization by allowing computation and data transfer to overlap. CUDA streams provide mechanisms for scheduling operations independently. A well-designed inference pipeline can transfer one input while another input is being processed by the GPU. However, synchronization requirements must be managed carefully to prevent incorrect output handling or unnecessary waiting.

For multi-camera systems, TensorRT deployment requires careful management of inference workloads. Several camera streams may generate images simultaneously, and each stream may have different processing priorities. The system may use multiple execution contexts, batching, asynchronous streams, or separate inference engines depending on hardware capacity. The design must balance throughput, response time, and memory consumption.

In edge AI systems, the ONNX and TensorRT workflow is particularly useful for deploying CNN models on NVIDIA Jetson platforms and embedded GPU computers. These devices often operate under strict power and thermal constraints. TensorRT optimization can reduce inference latency and improve computational efficiency, allowing the device to execute more perception tasks within its available resource budget.

For robotics and Physical AI, ONNX and TensorRT provide an important connection between model development and physical execution. A perception model trained on a workstation or server can be exported to ONNX and optimized for the GPU installed in a mobile robot. The resulting engine can then operate as part of a larger ROS 2-based perception pipeline, supporting object detection, segmentation, classification, and other visual intelligence functions.

However, deployment should not assume that an optimized model automatically satisfies real-time system requirements. Robot applications must also account for sensor synchronization, communication delays, control-loop scheduling, and actuator response. A neural network that executes quickly in isolation may still contribute to unacceptable end-to-end latency when integrated into a complete robotic system.

Error handling and monitoring are also important in production deployment. Input tensor dimensions, data types, memory availability, execution context state, and inference outputs should be checked. The system should detect invalid inputs, execution failures, and unexpected numerical results. Monitoring GPU utilization, memory usage, temperature, and inference latency can help identify performance degradation during long-running operation.

Model version management should be incorporated into the deployment workflow. Every ONNX model and TensorRT engine should be associated with a model version, training configuration, dataset version, export settings, and target hardware information. This makes it possible to reproduce previous deployments, compare model updates, and investigate differences in inference behavior. It also reduces the risk of deploying an engine that does not correspond to the intended model.

The ONNX and TensorRT workflow should be considered part of the broader model lifecycle rather than a one-time conversion operation. When the model architecture, weights, input resolution, quantization configuration, or target hardware changes, export and optimization may need to be repeated. Continuous validation ensures that model updates do not introduce unexpected accuracy or performance regressions.

Ultimately, ONNX and TensorRT provide complementary capabilities for efficient deep learning deployment. ONNX establishes a standardized and portable representation of trained neural networks, while TensorRT transforms compatible models into highly optimized inference engines for NVIDIA hardware. Their combined workflow enables systematic model export, numerical validation, precision optimization, hardware-specific execution, and performance benchmarking. When integrated with reproducible engineering practices and complete system-level evaluation, these technologies provide a foundation for deploying efficient CNNs in industrial computer vision, robotics, Edge AI, and Physical AI systems.

ONNX와 TensorRT는 학습된 딥러닝 모델을 최적화된 추론 환경에 배포하기 위한 중요한 기술이다. 모델 개발 과정에서는 PyTorch와 TensorFlow와 같은 프레임워크가 아키텍처 설계, 신경망 학습, 성능 평가, 실험 관리에 유연한 도구를 제공한다. 그러나 개발 과정에서 사용하는 실행 환경이 항상 실제 운영 환경에 적합한 것은 아니다. 서로 다른 하드웨어 플랫폼, 소프트웨어 의존성, 연산 요구사항으로 인해 모델을 표준화된 형식과 최적화된 실행 엔진으로 변환해야 할 수 있다.

개방형 신경망 교환(Open Neural Network Exchange, ONNX)은 서로 다른 프레임워크와 배포 환경에서 머신러닝 모델을 표현하기 위한 개방형 형식이다. ONNX는 모델의 연산, 텐서, 파라미터, 데이터 의존성을 설명하는 표준화된 연산 그래프(Computational Graph)를 정의한다. 이를 통해 PyTorch에서 개발된 모델을 원래의 학습 프레임워크를 추론 환경에 설치하지 않고도 다른 환경으로 이전하여 실행할 수 있다.

ONNX의 주요 목적은 상호운용성(Interoperability)을 제공하는 것이다. PyTorch로 개발된 신경망은 ONNX로 내보낸 다음 호환되는 추론 엔진에서 실행할 수 있다. 마찬가지로 TensorFlow 또는 기타 지원되는 프레임워크에서 개발된 모델도 ONNX 표현으로 변환할 수 있다. 이러한 모델 개발과 모델 실행의 분리는 배포 유연성을 높이고 다양한 컴퓨팅 환경으로 구성된 시스템에 대한 통합을 단순화한다.

ONNX 모델은 노드(Nodes), 에지(Edges), 초기화 데이터(Initializers), 입력 및 출력 정의로 구성된 연산 그래프를 포함한다. 노드는 합성곱(Convolution), 행렬 곱셈(Matrix Multiplication), 정규화(Normalization), 활성화(Activation), 풀링(Pooling)과 같은 수학적 연산을 나타낸다. 에지는 연산 사이에서 전달되는 텐서를 표현한다. 초기화 데이터는 학습된 가중치와 편향을 포함한 상수 값을 저장한다. 이러한 요소들이 함께 입력 데이터가 모델의 예측 결과로 변환되는 과정을 설명한다.

ONNX 형식은 정의된 입력, 출력, 속성, 자료형(Type) 사양을 갖는 연산자(Operators)를 사용한다. 일반적으로 Opset이라고 부르는 연산자 집합(Operator Set)은 지원되는 연산자 정의의 버전을 식별한다. 서로 다른 ONNX 런타임 환경은 서로 다른 Opset 버전을 지원할 수 있으므로 모델 내보내기 과정에서 호환성을 고려해야 한다. 적절한 Opset 버전을 선택하면 지원되지 않거나 구현 방식이 다른 연산자로 인해 발생하는 변환 문제를 방지할 수 있다.

모델 내보내기(Model Export) 과정은 원래의 개발 프레임워크에서 학습된 모델로부터 시작한다. 내보내기 전에 모델을 평가 모드(Inference Mode)로 설정하고 성능을 검증해야 한다. PyTorch에서는 일반적으로 \`model.eval()\`을 호출하여 드롭아웃(Dropout)과 같은 학습 전용 동작을 비활성화하고 배치 정규화(Batch Normalization)가 학습된 이동 통계값(Running Statistics)을 사용하도록 설정한다. 또한 대표적인 입력 텐서를 사용하여 모델을 테스트하고 출력 동작이 안정적인지 확인해야 한다.

PyTorch ONNX 내보내기 과정에서는 예제 입력을 사용하여 모델을 실행하고 추론에 필요한 연산을 캡처한다. 내보내기 과정은 결과 연산 그래프와 파라미터를 ONNX 표현으로 기록한다. 입력 및 출력 텐서의 이름, 차원, 자료형(Data Type), 동적 차원(Dynamic Dimensions) 정의를 신중하게 선택해야 한다. 내보낸 연산 그래프가 정상적이더라도 입력 사양이 잘못되면 런타임 오류가 발생할 수 있다.

고정 입력 형태(Fixed Input Shape)는 이미지 크기와 배치 크기를 예측할 수 있는 응용 분야에 적합한 경우가 많다. 그러나 일부 배포 환경에서는 동적 입력 차원(Dynamic Input Dimensions)이 필요하다. 예를 들어 이미지 처리 서비스는 서로 다른 이미지 크기를 수신하거나 가변적인 배치 크기를 처리할 수 있다. 내보내기 과정에서 동적 축(Dynamic Axes)을 지정하면 선택된 텐서 차원을 하나의 고정된 값으로 제한하지 않을 수 있다. 다만 동적 형태는 일부 추론 엔진에서 추가적인 최적화 제약을 발생시킬 수 있다.

ONNX 내보내기 과정은 원본 모델의 의도된 수치적 동작을 보존해야 한다. 지원되지 않거나 대상 Opset에서 다르게 표현되는 연산은 대체 구현이 필요할 수 있다. 사용자 정의 계층(Custom Layers), 특수 활성화 함수, 복잡한 제어 흐름 연산(Control-Flow Operations), 프레임워크별 연산자는 특히 주의해야 한다. 내보내기가 성공했다고 해서 결과 모델이 원본 모델과 동등한 예측 결과를 생성한다는 의미는 아니다.

따라서 ONNX 검증(ONNX Validation)은 워크플로의 필수 단계이다. 내보낸 모델은 ONNX Runtime을 사용하여 로드하고 원본 모델을 평가할 때 사용한 것과 동일한 대표 입력으로 실행할 수 있다. 결과 예측값은 PyTorch 또는 원래의 프레임워크에서 생성된 예측값과 비교해야 한다. 부동소수점 구현 방식, 연산자 대체, 실행 정밀도에 따라 수치적 차이가 발생할 수 있지만, 상당한 불일치가 발견되면 배포 전에 원인을 조사해야 한다.

ONNX Runtime은 ONNX 모델을 실행하기 위한 크로스 플랫폼 추론 엔진(Cross-Platform Inference Engine)을 제공한다. 여러 실행 제공자(Execution Providers)를 지원하므로 동일한 모델을 서로 다른 하드웨어 백엔드에서 실행할 수 있다. 설치된 환경에 따라 CPU, CUDA, TensorRT 및 기타 특수 가속 플랫폼을 위한 실행 제공자가 포함될 수 있다. 이러한 아키텍처는 모델 표현과 실제 하드웨어 실행 구현을 분리한다.

실행 제공자는 모델의 연산이 어디에서 실행되는지를 결정한다. CPU 실행 제공자는 프로세서를 사용하여 추론을 수행하고, CUDA 실행은 호환되는 NVIDIA GPU를 활용할 수 있다. TensorRT 실행은 NVIDIA 전용 최적화를 적용하여 GPU 추론 성능을 향상할 수 있다. 일부 제공자는 지원되는 연산자만 실행할 수 있으며, 대체 실행(Fallback Execution)이 설정된 경우 지원되지 않는 연산자는 다른 실행 제공자에 할당될 수 있다.

TensorRT는 NVIDIA의 고성능 딥러닝 추론 SDK이다. TensorRT는 NVIDIA GPU에서 학습된 신경망을 최적화하고 실행하도록 설계되었다. TensorRT는 모델의 연산 그래프를 분석하고 하드웨어 인식형 최적화(Hardware-Aware Optimization) 기법을 적용하여 실행 효율성을 향상한다. 이러한 기법에는 계층 융합(Layer Fusion), 커널 선택(Kernel Selection), 정밀도 최적화(Precision Optimization), 메모리 계획(Memory Planning), 중복 연산 제거가 포함된다.

ONNX와 TensorRT의 관계는 NVIDIA 기반 배포 환경에서 특히 중요하다. ONNX는 학습된 모델을 표준화된 형태로 제공하고, TensorRT는 해당 표현을 최적화된 추론 엔진으로 변환한다. 이러한 분리를 통해 엔지니어는 이식 가능한 모델 산출물(Portable Model Artifact)을 유지하면서 개별 GPU 플랫폼에 맞는 하드웨어별 실행 엔진을 생성할 수 있다.

TensorRT 최적화 워크플로는 일반적으로 ONNX 모델을 파싱(Parsing)하는 과정에서 시작한다. TensorRT 파서는 연산 그래프를 읽고 필요한 연산자가 지원되는지 확인한 다음 호환되는 연산을 TensorRT 내부 표현으로 변환한다. 이후 빌더(Builder)는 그래프를 분석하고 대상 GPU, 입력 차원, 정밀도 설정, 사용 가능한 메모리를 기반으로 최적화된 실행 전략을 선택한다.

TensorRT 최적화는 여러 연산을 하나의 실행 커널로 결합할 수 있다. 이러한 과정을 계층 융합(Layer Fusion)이라고 한다. 예를 들어 합성곱, 배치 정규화, 활성화 연산은 하나의 융합 연산으로 결합될 수 있다. 융합은 중간 메모리 전송과 커널 실행 오버헤드를 줄여 실행 효율성을 향상한다. 융합 가능성은 네트워크 구조, 연산자 호환성, 선택된 정밀도에 따라 달라진다.

커널 선택(Kernel Selection)은 또 다른 중요한 최적화 메커니즘이다. 하나의 수학적 연산에도 여러 GPU 구현 방식이 존재할 수 있다. TensorRT는 후보 커널을 평가하고 대상 하드웨어에서 효율적으로 작동할 것으로 예상되는 구성을 선택한다. 서로 다른 합성곱 알고리즘은 텐서 차원, 채널 수, 커널 크기, 메모리 가용성에 따라 서로 다른 성능 특성을 가질 수 있다.

TensorRT는 추론 과정에서 중간 텐서를 관리하기 위해 메모리 계획(Memory Planning)도 수행한다. 신경망에서는 정보가 연산 그래프를 따라 전달되는 동안 다수의 임시 활성화 텐서가 생성된다. 이러한 텐서는 반드시 전체 실행 시간 동안 메모리에 유지될 필요는 없다. TensorRT는 텐서의 사용 수명을 분석하고 중간 값이 더 이상 필요하지 않을 때 메모리 영역을 재사용하여 최대 메모리 소비를 줄일 수 있다.

정밀도 최적화(Precision Optimization)는 TensorRT의 또 다른 주요 기능이다. TensorRT는 FP32, FP16 및 호환되는 하드웨어와 설정에서 INT8 실행을 지원한다. FP16은 FP32와 비교하여 부동소수점 연산의 메모리 요구량과 연산 비용을 줄인다. INT8은 모델과 하드웨어가 효율적인 정수 연산을 지원하는 경우 메모리 대역폭과 연산 요구량을 추가로 줄일 수 있다.

대상 GPU가 적절한 하드웨어 가속을 제공한다면 FP16 최적화는 일반적으로 간단하게 적용할 수 있다. TensorRT는 지원되는 연산에 FP16 커널을 선택하고 필요한 경우 더 높은 정밀도를 유지할 수 있다. 이러한 혼합 정밀도 실행(Mixed-Precision Execution)은 수치 정확도와 연산 효율성 사이의 균형을 제공한다. 그러나 수치적 차이가 허용 가능한 수준인지 확인하기 위해 최종 추론 결과를 원본 FP32 모델과 비교해야 한다.

INT8 최적화는 일반적으로 추가적인 보정(Calibration) 또는 양자화 정보(Quantization Information)를 필요로 한다. 보정 과정에서는 대표적인 입력 데이터를 모델에 통과시켜 중간 활성화의 동적 범위(Dynamic Ranges)를 추정한다. TensorRT는 이러한 범위를 사용하여 지원되는 연산의 양자화 파라미터를 결정한다. 부정확한 활성화 범위는 값의 클리핑(Clipping)을 유발하고 예측 정확도를 낮출 수 있으므로 보정 데이터셋은 실제 배포 환경을 반영해야 한다.

보정 데이터는 실제 운영 중 예상되는 조명 조건, 물체 외관, 배경, 방향 및 기타 변화를 포함해야 한다. 산업 검사에서는 정상적인 생산 조건과 관련 결함 패턴을 모두 포함해야 한다. 모바일 로봇에서는 조명 변화, 장면 구성, 카메라 움직임, 환경 조건의 변화를 반영해야 한다. 대표성 있는 보정 데이터는 신뢰할 수 있는 INT8 추론을 유지하는 데 필수적이다.

TensorRT는 내보내기 과정에서 지원되는 양자화 정보가 보존된 경우 양자화 인식 학습(Quantization-Aware Training, QAT) 모델도 사용할 수 있다. 이 접근 방식에서는 학습 중 양자화 효과를 반영하여 네트워크가 낮은 수치 정밀도에 적응하도록 한다. 결과 모델은 특히 네트워크가 INT8 수치 오차에 민감한 경우 직접적인 사후 학습 양자화(Post-Training Quantization)보다 더 높은 정확도를 달성할 수 있다.

TensorRT 배포의 중요한 구성 요소 중 하나는 동적 입력 형태(Dynamic Input Shapes)를 위한 최적화 프로파일(Optimization Profile)이다. 모델이 가변적인 차원을 입력으로 받을 수 있다면 TensorRT는 최소, 최적, 최대 입력 형태를 요구할 수 있다. 최소 형태는 지원되는 가장 작은 입력을 정의하고, 최적 형태는 성능 최적화를 목표로 하는 구성을 나타내며, 최대 형태는 허용되는 입력의 상한을 정의한다. 이러한 프로파일을 통해 엔진은 제어된 동적 작업 부하(Dynamic Workloads)를 지원할 수 있다.

최적화 프로파일의 선택은 성능과 메모리 요구량 모두에 영향을 미친다. 매우 넓은 입력 차원 범위를 지원하는 프로파일은 최적화 기회를 줄이거나 메모리 요구량을 증가시킬 수 있다. 반대로 좁은 프로파일은 더 나은 성능을 제공할 수 있지만 지원되는 입력 범위를 제한한다. 따라서 프로파일은 임의의 최대값이 아니라 실제 응용 시스템의 요구사항을 기반으로 설계해야 한다.

TensorRT 엔진은 특정 하드웨어 및 소프트웨어 환경에 맞게 생성된다. 하나의 GPU 아키텍처에 최적화된 엔진이 기능이 다른 GPU 아키텍처에서 직접 실행되지 않을 수 있다. TensorRT 버전, CUDA 환경, GPU 아키텍처, 정밀도 설정, 최적화 프로파일은 모두 엔진 호환성에 영향을 미칠 수 있다. 따라서 실제 운영 환경에서는 이러한 의존성을 기록하고 필요한 경우 엔진을 다시 생성해야 한다.

ONNX 모델과 TensorRT 엔진의 차이를 이해하는 것은 중요하다. ONNX는 상대적으로 이식성이 높은 모델 표현인 반면, TensorRT 엔진은 최적화된 실행 산출물(Execution Artifact)이다. ONNX 파일은 서로 다른 호환 플랫폼에서 엔진을 생성하기 위한 원본으로 사용할 수 있다. TensorRT 엔진은 일반적으로 특정 지원 환경에서 실행하기 위한 것이며, 하드웨어나 소프트웨어 구성이 변경되면 다시 생성해야 할 수 있다.

실용적인 배포 워크플로에는 재현 가능한 내보내기, 검증, 최적화, 벤치마킹 단계가 포함되어야 한다. 원본 학습 모델은 기준 산출물(Reference Artifact)로 보존해야 한다. 내보낸 ONNX 모델은 독립적으로 검증해야 하며, TensorRT 엔진은 문서화된 설정을 사용하여 생성해야 한다. 입력 형태, 정밀도 모드, 보정 데이터셋, 소프트웨어 버전, 하드웨어 구성은 향후 재현을 위해 기록해야 한다.

성능 평가에서는 모델 실행 시간과 전체 응용 프로그램 지연 시간(Complete Application Latency)을 구분해야 한다. TensorRT는 신경망 추론 시간을 크게 줄일 수 있지만 실제 컴퓨터 비전 파이프라인에는 이미지 획득(Image Acquisition), 전처리(Preprocessing), 메모리 전송(Memory Transfer), 후처리(Postprocessing), 결과 통신(Result Communication)도 포함된다. 신경망 실행이 최적화된 이후에는 이러한 작업이 주요 병목 현상(Bottleneck)이 될 수 있다.

실시간 객체 탐지(Real-Time Object Detection)에서 전처리에는 이미지 크기 조정(Resizing), 정규화(Normalization), 색상 변환(Color Conversion), 텐서 준비(Tensor Preparation)가 포함될 수 있다. 후처리에는 신뢰도 필터링(Confidence Filtering), 비최대 억제(Non-Maximum Suppression), 경계 상자 변환(Bounding-Box Conversion), 객체 추적 통합(Object Tracking Integration)이 포함될 수 있다. 이러한 작업이 GPU 추론과 동시에 CPU에서 수행된다면 추가적인 메모리 전송과 동기화로 인해 전체 지연 시간이 증가할 수 있다. 따라서 효율적인 배포를 위해서는 전체 파이프라인을 최적화해야 한다.

벤치마킹은 성능 측정을 수집하기 전에 워밍업 반복(Warm-up Iterations)을 포함해야 한다. 최초 추론 호출에는 메모리 할당, 런타임 초기화, 커널 선택 및 기타 준비 작업이 포함될 수 있다. 이러한 작업은 초기 측정값을 정상적인 지속 실행 성능과 다르게 만들 수 있다. 안정적인 조건에서 반복적으로 측정하면 평균 지연 시간과 처리량에 대한 더 신뢰할 수 있는 추정치를 얻을 수 있다.

실시간 응용에서는 지연 시간 분포(Latency Distribution)도 중요하다. 평균 추론 시간만으로는 간헐적으로 발생하는 실행 지연을 파악할 수 없다. P50, P95, P99 지연 시간과 같은 측정값은 응답 시간의 일관성에 대한 추가 정보를 제공한다. 자율 로봇과 산업 검사 시스템에서는 가능한 가장 낮은 평균 지연 시간보다 예측 가능한 최악의 실행 동작(Worst-Case Behavior)이 더 중요할 수 있다.

메모리 소비는 추론 속도와 함께 평가해야 한다. TensorRT 엔진은 모델 파라미터, 중간 활성화, 실행 컨텍스트(Execution Contexts), 입력 및 출력 버퍼, 런타임 자원을 위한 메모리를 필요로 한다. 여러 추론 스트림을 동시에 실행하면 추가 메모리가 필요할 수 있다. 따라서 배포 계획에서는 직렬화된 엔진 파일 크기만 고려하지 말고 전체 응용 프로그램이 소비하는 메모리를 평가해야 한다.

비동기 실행(Asynchronous Execution)은 연산과 데이터 전송을 중첩하여 GPU 활용률을 향상할 수 있다. CUDA 스트림(CUDA Streams)은 연산을 독립적으로 예약할 수 있는 메커니즘을 제공한다. 잘 설계된 추론 파이프라인은 하나의 입력이 GPU에서 처리되는 동안 다른 입력을 전송할 수 있다. 그러나 잘못된 출력 처리나 불필요한 대기를 방지하기 위해 동기화 요구사항을 신중하게 관리해야 한다.

다중 카메라 시스템에서 TensorRT를 배포하려면 추론 작업 부하를 신중하게 관리해야 한다. 여러 카메라 스트림이 동시에 이미지를 생성할 수 있으며, 각 스트림은 서로 다른 처리 우선순위를 가질 수 있다. 하드웨어 용량에 따라 여러 실행 컨텍스트, 배치 처리(Batching), 비동기 스트림(Asynchronous Streams), 개별 추론 엔진을 사용할 수 있다. 시스템 설계에서는 처리량, 응답 시간, 메모리 소비 사이의 균형을 유지해야 한다.

엣지 AI 시스템에서 ONNX와 TensorRT 워크플로는 NVIDIA Jetson 플랫폼과 임베디드 GPU 컴퓨터에 CNN 모델을 배포하는 데 특히 유용하다. 이러한 장치는 엄격한 전력 및 열적 제약 조건에서 작동하는 경우가 많다. TensorRT 최적화는 추론 지연 시간을 줄이고 연산 효율성을 향상하여 장치가 사용 가능한 자원 범위 내에서 더 많은 지각 작업을 수행할 수 있도록 한다.

로보틱스와 물리적 AI(Physical AI)에서 ONNX와 TensorRT는 모델 개발과 실제 물리적 실행을 연결하는 중요한 기술을 제공한다. 워크스테이션이나 서버에서 학습된 지각 모델은 ONNX로 내보낸 다음 모바일 로봇에 설치된 GPU에 맞게 최적화할 수 있다. 이후 생성된 엔진은 ROS 2 기반 지각 파이프라인의 일부로 작동하면서 객체 탐지, 분할, 분류 및 기타 시각 지능 기능을 지원할 수 있다.

그러나 최적화된 모델이 자동으로 실시간 시스템 요구사항을 충족한다고 가정해서는 안 된다. 로봇 응용에서는 센서 동기화(Sensor Synchronization), 통신 지연(Communication Delays), 제어 루프 스케줄링(Control-Loop Scheduling), 액추에이터 응답(Actuator Response)도 고려해야 한다. 독립적으로는 빠르게 실행되는 신경망이라도 전체 로봇 시스템에 통합되면 허용할 수 없는 종단 간 지연 시간(End-to-End Latency)을 유발할 수 있다.

오류 처리(Error Handling)와 모니터링(Monitoring)도 실제 운영 환경의 배포에서 중요하다. 입력 텐서 차원, 자료형, 메모리 가용성, 실행 컨텍스트 상태, 추론 결과를 확인해야 한다. 시스템은 유효하지 않은 입력, 실행 실패, 예상하지 못한 수치 결과를 감지해야 한다. GPU 활용률, 메모리 사용량, 온도, 추론 지연 시간을 모니터링하면 장시간 작동 중 발생하는 성능 저하를 식별하는 데 도움을 줄 수 있다.

모델 버전 관리(Model Version Management)는 배포 워크플로에 포함되어야 한다. 모든 ONNX 모델과 TensorRT 엔진은 모델 버전, 학습 설정, 데이터셋 버전, 내보내기 설정, 대상 하드웨어 정보와 연결되어야 한다. 이를 통해 이전 배포를 재현하고, 모델 업데이트를 비교하며, 추론 동작의 차이를 조사할 수 있다. 또한 의도한 모델과 일치하지 않는 엔진이 배포되는 위험을 줄일 수 있다.

ONNX와 TensorRT 워크플로는 일회성 변환 작업이 아니라 더 광범위한 모델 수명주기(Model Lifecycle)의 일부로 고려해야 한다. 모델 아키텍처, 가중치, 입력 해상도, 양자화 설정 또는 대상 하드웨어가 변경되면 내보내기와 최적화 과정을 다시 수행해야 할 수 있다. 지속적인 검증(Continuous Validation)은 모델 업데이트로 인해 예상하지 못한 정확도 또는 성능 저하가 발생하지 않도록 보장한다.

궁극적으로 ONNX와 TensorRT는 효율적인 딥러닝 배포를 위한 상호 보완적인 기능을 제공한다. ONNX는 학습된 신경망을 표준화되고 이식 가능한 형태로 표현하며, TensorRT는 호환되는 모델을 NVIDIA 하드웨어에 최적화된 고성능 추론 엔진으로 변환한다. 이들의 결합된 워크플로는 체계적인 모델 내보내기, 수치 검증, 정밀도 최적화, 하드웨어별 실행, 성능 벤치마킹을 가능하게 한다. 재현 가능한 엔지니어링 방식과 완전한 시스템 수준 평가를 통합하면 산업용 컴퓨터 비전(Industrial Computer Vision), 로보틱스(Robotics), 엣지 AI(Edge AI), 물리적 AI(Physical AI) 시스템에 효율적인 CNN을 배포하기 위한 기반을 제공한다.

## 13.06 Edge AI Deployment Case [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Edge AI deployment refers to executing artificial intelligence models directly on or near the devices that generate and consume data, rather than sending every input to a remote cloud server. In computer vision applications, this means that cameras, embedded computers, industrial controllers, mobile robots, and autonomous machines can perform image analysis locally. This architecture reduces dependence on continuous network connectivity and enables systems to respond to visual information with lower communication latency.

The main motivation for Edge AI is the growing demand for intelligent systems that operate in real time under limited computational resources. Cloud-based inference can provide access to powerful GPUs and large computing infrastructure, but transferring continuous image streams introduces communication overhead, bandwidth requirements, and potential delays. Edge deployment moves computation closer to the physical environment, allowing perception and decision-making to occur within the operational system.

In traditional cloud-based computer vision, images captured by cameras are transmitted to remote servers for preprocessing, neural network inference, and postprocessing. The resulting predictions are then returned to the local application. Although this architecture can support computationally intensive models, it depends on network availability and predictable communication performance. For industrial automation and robotics, even temporary communication interruptions may affect operational continuity.

Edge AI changes this architecture by placing trained CNN models directly on local computing platforms. Images can be processed near the camera, and detection or classification results can be delivered to the application without requiring a remote inference request. The cloud may still be used for model training, centralized monitoring, data storage, and fleet management, but immediate perception functions remain available locally.

A practical Edge AI system typically contains sensors, an edge computing platform, an inference runtime, application software, and communication interfaces. Sensors provide visual and environmental observations, while the edge computer performs data processing and model inference. Application software interprets the predictions and communicates with other system components. The cloud or on-premises infrastructure can support centralized model management and long-term analytics.

The selection of an edge computing platform is one of the most important deployment decisions. Different platforms provide different balances among computational performance, memory capacity, power consumption, physical dimensions, thermal characteristics, and software compatibility. A model that performs efficiently on a workstation GPU may not provide acceptable latency or throughput on a smaller embedded processor. Therefore, model selection and hardware selection should be performed together.

Embedded AI platforms commonly include CPUs, GPUs, and dedicated neural processing units. CPUs provide general-purpose processing capabilities and are suitable for preprocessing, application logic, and some inference workloads. GPUs accelerate parallel numerical operations and are particularly effective for CNN-based computer vision. Neural processing units are specialized accelerators designed to execute supported neural network operations efficiently with reduced power consumption.

NVIDIA Jetson platforms are widely used in robotics, industrial vision, and embedded AI applications. They integrate ARM-based CPU components with NVIDIA GPU architectures and provide software support through CUDA, cuDNN, TensorRT, and related libraries. This integration allows developers to deploy CNN models using familiar GPU programming and inference optimization workflows while operating within an embedded power and thermal budget.

The appropriate Jetson platform depends on the complexity of the perception workload. Smaller devices can support lightweight image classification, object detection, and basic visual processing. More powerful platforms provide additional GPU resources and memory bandwidth for higher-resolution images, multiple camera streams, and larger neural networks. The actual deployment configuration should be determined through workload-specific benchmarking rather than theoretical hardware specifications alone.

An Edge AI deployment case can be developed around an industrial visual inspection system. Consider a production line where a camera observes products moving along a conveyor belt. The system must identify product categories, detect abnormal appearances, determine object positions, and generate inspection results with sufficiently low latency. Sending every image to a remote cloud service may introduce unnecessary communication delays and increase network requirements.

In this application, an industrial camera captures images continuously or in response to hardware triggers. The image stream is delivered to an edge computer through a USB, GigE Vision, or other supported interface. The edge application receives the image, performs preprocessing, executes a CNN model, and converts the predictions into inspection decisions. Results can then be sent to a programmable logic controller (PLC), manufacturing execution system (MES), or other production equipment.

The camera configuration directly influences the computational requirements of the inspection system. Image resolution, frame rate, exposure time, pixel format, and acquisition synchronization determine the characteristics of incoming data. Higher resolution may improve the detection of small defects, but it also increases memory consumption and preprocessing requirements. The selected input resolution must therefore balance visual information quality with available inference capacity.

Image preprocessing prepares camera data for neural network execution. Common operations include resizing, color conversion, normalization, cropping, and tensor formatting. These operations must match the preprocessing configuration used during model training. Incorrect color channel ordering, normalization values, or image scaling can significantly reduce prediction accuracy even when the CNN model itself is correctly deployed.

The trained CNN model is typically exported from its development framework into a deployment-compatible representation. PyTorch models can be exported to ONNX, allowing the computational graph and trained parameters to be transferred to compatible inference environments. ONNX Runtime or NVIDIA TensorRT can then execute the model on the selected edge platform. This separation between training and inference simplifies deployment and allows model optimization without changing the original training workflow.

TensorRT optimization can improve inference performance by selecting hardware-efficient kernels, fusing compatible operations, reusing memory, and applying lower numerical precision. FP16 inference is particularly useful on compatible NVIDIA GPUs because it reduces memory requirements and can increase computational throughput. INT8 quantization can provide additional efficiency when appropriate calibration or quantization-aware training is performed and the target hardware supports efficient integer operations.

The deployment process should preserve numerical consistency between the original model and the optimized model. After exporting a model to ONNX, predictions should be compared with the original PyTorch implementation. The optimized TensorRT engine should then be evaluated using identical input images. Small numerical differences may be acceptable, but significant changes in detection confidence, classification results, or localization accuracy require further investigation.

Model accuracy is only one dimension of edge deployment quality. A production system must also satisfy inference latency, throughput, memory consumption, energy efficiency, and operational reliability requirements. A model with excellent validation accuracy may still be unsuitable if it cannot process incoming images quickly enough. Conversely, a very fast model may be unacceptable if its detection accuracy is insufficient for the intended application.

Inference latency represents the time required to process an individual input and generate a prediction. In a conveyor inspection system, latency determines how quickly the system can identify an object and communicate the result to downstream equipment. If the conveyor moves continuously, the complete processing delay must remain within the available time window for inspection and product handling.

Throughput represents the number of inputs that can be processed within a given period. It is commonly measured in frames per second (FPS) or images per second. A system processing multiple camera streams must satisfy the combined throughput requirements of all active cameras. High throughput does not necessarily guarantee low individual response latency, particularly when large batches or queued processing are used.

End-to-end latency should be measured across the complete application pipeline. The relevant processing stages include image acquisition, data transfer, preprocessing, neural network inference, postprocessing, communication, and output handling. Optimizing only the CNN execution time may not significantly improve the complete system if image transfer or postprocessing remains the dominant bottleneck.

Memory management is another important consideration in embedded deployment. Edge devices frequently have limited physical memory shared among the CPU, GPU, operating system, and application processes. Model parameters, activation tensors, camera buffers, preprocessing data, and inference contexts all consume memory. Multiple simultaneous camera streams can increase memory requirements substantially, making careful buffer allocation and memory reuse essential.

Power consumption affects the operational cost and thermal stability of edge systems. Embedded computers may operate continuously inside industrial cabinets, mobile robots, or compact enclosures where cooling capacity is limited. High computational utilization can increase temperature and trigger thermal throttling, reducing sustained inference performance. Therefore, deployment testing should include extended operation under realistic ambient temperature and cooling conditions.

Thermal management must be considered during both hardware selection and system integration. Passive cooling may be sufficient for low-power devices, while higher-performance platforms may require active cooling or carefully designed airflow. The physical placement of the edge computer, ventilation paths, dust protection, and enclosure temperature can all affect sustained performance. Short benchmark measurements cannot reliably represent long-term operational behavior.

Edge AI deployment also requires careful management of software dependencies. Operating system versions, GPU drivers, CUDA versions, inference libraries, model formats, and application dependencies must remain compatible. A model that executes correctly in a development environment may fail after deployment because of differences in software versions or unsupported operators. A reproducible software environment reduces these risks.

Containerization can help standardize deployment environments. Docker containers allow applications and their dependencies to be packaged together, reducing inconsistencies between development and production systems. However, GPU access, device permissions, driver compatibility, and hardware interfaces must still be configured correctly. Containers simplify application management but do not eliminate the need for platform-specific validation.

For robotics applications, Edge AI models are frequently integrated into the Robot Operating System 2 (ROS 2). ROS 2 provides communication mechanisms through topics, services, and actions, allowing perception nodes to exchange information with other robotic components. A camera node can publish images, an inference node can generate detections, and navigation or manipulation nodes can consume the resulting information.

A typical ROS 2 perception pipeline separates sensor acquisition, preprocessing, inference, and postprocessing into manageable software components. This modular architecture improves maintainability and allows individual components to be optimized independently. However, message serialization, transport overhead, queue management, and synchronization can influence total latency. The pipeline should be designed to minimize unnecessary copying and ensure that processing results correspond to the correct sensor timestamps.

Sensor synchronization is particularly important when multiple cameras or different sensor types are involved. A robot may combine RGB images, depth measurements, LiDAR observations, and inertial data. If these observations are not properly synchronized, the perception system may associate information from different moments in time. Such inconsistencies can reduce localization accuracy, object tracking stability, and environmental understanding.

Edge AI systems should also distinguish between immediate inference and centralized learning. The edge device typically executes a trained model and produces local predictions, while the cloud or on-premises server manages large-scale training and model updates. This separation allows computationally intensive training to occur on powerful infrastructure without requiring the robot or industrial device to transmit every inference request.

Model updates should follow a controlled deployment process. A newly trained model should be evaluated using representative datasets, validated against the existing production model, and optimized for the target edge hardware. Only after successful testing should it be released to operational devices. Version management allows engineers to identify which model is running on each device and to restore a previous version if unexpected performance degradation occurs.

Fleet management becomes important when many edge devices are deployed across different locations. Each device may have different hardware configurations, software versions, sensor arrangements, and environmental conditions. Centralized monitoring can collect model versions, inference latency, hardware utilization, error rates, and operational status. This information helps identify devices that require maintenance or software updates.

Network connectivity should be treated as an additional capability rather than an absolute requirement for basic edge inference. A robust edge application should continue performing its essential local perception functions when cloud connectivity is temporarily unavailable. When connectivity is restored, the device can synchronize logs, upload selected data, receive model updates, and communicate operational information with centralized services.

Data management and privacy are also important aspects of Edge AI deployment. Processing images locally can reduce the need to transmit sensitive visual information to external servers. The system can retain selected metadata, detection results, or anonymized samples instead of continuously transferring complete image streams. Data retention policies should be designed according to operational, security, and regulatory requirements.

A production deployment should include monitoring and fault detection mechanisms. The system should monitor camera availability, image acquisition rates, inference latency, memory utilization, GPU temperature, and communication status. Abnormal conditions should generate appropriate warnings or trigger predefined recovery procedures. Monitoring provides visibility into operational behavior and helps prevent small technical problems from developing into production interruptions.

Reliability requirements are especially important in industrial automation and autonomous robotics. An edge device should handle invalid images, temporary sensor interruptions, inference failures, and communication errors without causing uncontrolled system behavior. The application should define safe fallback behavior when perception results are unavailable or confidence levels are insufficient. Safety-related decisions should not depend exclusively on a single CNN prediction.

Model confidence should be interpreted carefully during deployment. Detection confidence scores are not necessarily calibrated probabilities of correctness. A system may need confidence thresholds, temporal consistency checks, multiple-sensor confirmation, or rule-based validation before taking an operational action. This is particularly important when a detection result can trigger a physical movement, product rejection, or machine operation.

An effective Edge AI case study should compare several model and hardware configurations under identical conditions. Candidate models may include conventional CNNs, lightweight architectures such as MobileNet, and optimized detection networks. Each configuration should be evaluated using the same input resolution, dataset, preprocessing pipeline, and measurement procedure. This makes it possible to identify the most appropriate balance between accuracy, latency, throughput, and resource consumption.

The comparison should also include different optimization techniques. Depthwise separable convolution can reduce convolutional computation, pruning can remove unnecessary parameters, and FP16 or INT8 quantization can reduce numerical storage requirements. ONNX and TensorRT can then provide standardized model conversion and hardware-specific inference optimization. Combining these methods may produce substantial efficiency improvements, but each stage should be validated independently.

For example, an industrial inspection system may begin with an FP32 CNN model running on an embedded GPU. The original model provides a reference for accuracy and latency. After ONNX export and TensorRT optimization, the system can evaluate FP16 execution. If additional efficiency is required, INT8 quantization can be tested using representative calibration images. The final configuration should be selected based on complete pipeline performance rather than isolated benchmark results.

The same methodology can be applied to mobile robots. A robot equipped with multiple cameras may need to perform object detection, classification, tracking, and semantic understanding while simultaneously executing localization and navigation. A single large model may consume too much computational capacity. A collection of specialized lightweight models can distribute processing requirements more effectively, provided that their combined resource consumption remains within the available hardware budget.

In Physical AI systems, Edge AI is not merely a method for reducing cloud communication costs. It is a fundamental architectural layer that connects digital intelligence with physical operation. The edge computing platform receives observations from the physical environment, transforms them into machine-readable representations, and provides information to planning and control systems. This local intelligence supports responsive interaction with dynamic environments.

The relationship between edge, on-premises, and cloud computing can be organized into a hierarchical architecture. Edge devices perform immediate perception and local decision support. On-premises infrastructure can coordinate multiple devices, aggregate sensor information, manage site-level models, and support fleet intelligence. Cloud infrastructure can provide large-scale training, foundation models, centralized analytics, and long-term knowledge management. This division allows each computing layer to perform tasks appropriate to its resources and operational responsibilities.

Ultimately, successful Edge AI deployment requires the integration of efficient CNN architectures, optimized inference engines, suitable embedded hardware, reliable sensor pipelines, and robust application software. Model compression alone cannot guarantee successful operation, and high-performance hardware alone cannot compensate for poorly designed data pipelines or inadequate system validation. A complete deployment strategy must evaluate accuracy, latency, throughput, memory, power, thermal stability, connectivity, and reliability under realistic operating conditions. When these elements are designed together, Edge AI becomes a practical foundation for industrial computer vision, autonomous robotics, and Physical AI systems that must operate continuously and intelligently in the physical world.

엣지 AI 배포(Edge AI Deployment)는 모든 입력 데이터를 원격 클라우드 서버로 전송하는 대신, 데이터를 생성하고 사용하는 장치 자체 또는 그 주변에서 인공지능 모델을 직접 실행하는 것을 의미한다. 컴퓨터 비전 응용 분야에서는 카메라, 임베디드 컴퓨터, 산업용 컨트롤러, 모바일 로봇, 자율 기계가 이미지 분석을 로컬에서 수행하는 것을 의미한다. 이러한 아키텍처는 지속적인 네트워크 연결에 대한 의존성을 줄이고 물리적 환경에서 시각 정보에 더욱 낮은 통신 지연 시간으로 대응할 수 있도록 한다.

엣지 AI의 주요 목적은 제한된 연산 자원에서도 실시간으로 작동하는 지능형 시스템에 대한 요구가 증가하고 있다는 점에 있다. 클라우드 기반 추론은 강력한 GPU와 대규모 컴퓨팅 인프라에 접근할 수 있지만, 지속적인 이미지 스트림을 전송하면 통신 오버헤드, 대역폭 요구량, 잠재적인 지연이 발생한다. 엣지 배포는 연산을 물리적 환경에 더 가까운 곳으로 이동시켜 지각과 의사결정이 운영 시스템 내부에서 이루어지도록 한다.

전통적인 클라우드 기반 컴퓨터 비전에서는 카메라가 촬영한 이미지를 전처리, 신경망 추론, 후처리를 수행하는 원격 서버로 전송한다. 이후 생성된 예측 결과가 로컬 응용 프로그램으로 반환된다. 이러한 아키텍처는 연산 집약적인 모델을 지원할 수 있지만, 네트워크 가용성과 예측 가능한 통신 성능에 의존한다. 산업 자동화와 로보틱스에서는 일시적인 통신 중단조차 운영 연속성에 영향을 미칠 수 있다.

엣지 AI는 학습된 CNN 모델을 로컬 컴퓨팅 플랫폼에 직접 배치함으로써 이러한 아키텍처를 변화시킨다. 이미지는 카메라 주변에서 처리할 수 있으며, 탐지 또는 분류 결과를 원격 추론 요청 없이 응용 프로그램에 전달할 수 있다. 클라우드는 여전히 모델 학습, 중앙 집중식 모니터링, 데이터 저장, 로봇 및 장비 플릿 관리에 활용할 수 있지만, 즉각적인 지각 기능은 로컬에서 유지된다.

실용적인 엣지 AI 시스템은 일반적으로 센서, 엣지 컴퓨팅 플랫폼, 추론 런타임(Inference Runtime), 응용 소프트웨어, 통신 인터페이스로 구성된다. 센서는 시각적 관측 정보와 환경 정보를 제공하고, 엣지 컴퓨터는 데이터 처리와 모델 추론을 수행한다. 응용 소프트웨어는 예측 결과를 해석하고 다른 시스템 구성 요소와 정보를 교환한다. 클라우드 또는 온프레미스(On-Premises) 인프라는 중앙 집중식 모델 관리와 장기적인 분석을 지원할 수 있다.

엣지 컴퓨팅 플랫폼의 선택은 가장 중요한 배포 의사결정 중 하나이다. 서로 다른 플랫폼은 연산 성능, 메모리 용량, 전력 소비, 물리적 크기, 열적 특성, 소프트웨어 호환성 측면에서 서로 다른 균형을 제공한다. 워크스테이션 GPU에서 효율적으로 실행되는 모델이라도 소형 임베디드 프로세서에서는 허용 가능한 지연 시간이나 처리량을 제공하지 못할 수 있다. 따라서 모델 선택과 하드웨어 선택은 함께 수행해야 한다.

임베디드 AI 플랫폼은 일반적으로 CPU, GPU, 전용 신경망 처리 장치(Neural Processing Units)를 포함한다. CPU는 범용 처리 기능을 제공하며 전처리, 응용 프로그램 로직, 일부 추론 작업에 적합하다. GPU는 병렬 수치 연산을 가속하며 CNN 기반 컴퓨터 비전에 특히 효과적이다. 신경망 처리 장치는 지원되는 신경망 연산을 낮은 전력 소비로 효율적으로 실행하도록 설계된 특수 가속기이다.

NVIDIA Jetson 플랫폼은 로보틱스, 산업용 비전, 임베디드 AI 응용 분야에서 널리 사용된다. Jetson은 ARM 기반 CPU 구성 요소와 NVIDIA GPU 아키텍처를 통합하고 CUDA, cuDNN, TensorRT 및 관련 라이브러리를 통한 소프트웨어 지원을 제공한다. 이러한 통합을 통해 개발자는 임베디드 환경의 전력 및 열적 예산 내에서 익숙한 GPU 프로그래밍과 추론 최적화 워크플로를 활용하여 CNN 모델을 배포할 수 있다.

적절한 Jetson 플랫폼은 지각 작업의 복잡성에 따라 달라진다. 소형 장치는 경량 이미지 분류, 객체 탐지, 기본적인 시각 처리 작업을 지원할 수 있다. 더 높은 성능의 플랫폼은 고해상도 이미지, 다중 카메라 스트림, 대규모 신경망을 처리하기 위한 추가 GPU 자원과 메모리 대역폭을 제공한다. 실제 배포 구성은 이론적인 하드웨어 사양만이 아니라 작업별 벤치마킹을 통해 결정해야 한다.

산업용 시각 검사 시스템을 중심으로 엣지 AI 배포 사례를 구성할 수 있다. 컨베이어 벨트를 따라 이동하는 제품을 카메라로 관찰하는 생산 라인을 가정해 보자. 시스템은 제품 종류를 식별하고, 비정상적인 외관을 탐지하며, 물체의 위치를 판단하고, 충분히 낮은 지연 시간으로 검사 결과를 생성해야 한다. 모든 이미지를 원격 클라우드 서비스로 전송하면 불필요한 통신 지연이 발생하고 네트워크 요구량이 증가할 수 있다.

이 응용 시스템에서는 산업용 카메라가 연속적으로 또는 하드웨어 트리거(Hardware Trigger)에 반응하여 이미지를 촬영한다. 이미지 스트림은 USB, GigE Vision 또는 기타 지원되는 인터페이스를 통해 엣지 컴퓨터로 전달된다. 엣지 응용 프로그램은 이미지를 수신하고 전처리를 수행한 다음 CNN 모델을 실행하여 예측 결과를 검사 판단으로 변환한다. 이후 결과는 프로그래머블 로직 컨트롤러(Programmable Logic Controller, PLC), 제조 실행 시스템(Manufacturing Execution System, MES) 또는 기타 생산 설비로 전달할 수 있다.

카메라 구성은 검사 시스템의 연산 요구사항에 직접적인 영향을 미친다. 이미지 해상도, 프레임 속도(Frame Rate), 노출 시간(Exposure Time), 픽셀 형식(Pixel Format), 영상 획득 동기화(Acquisition Synchronization)는 입력 데이터의 특성을 결정한다. 높은 해상도는 작은 결함의 탐지 성능을 향상할 수 있지만 메모리 소비와 전처리 요구량도 증가시킨다. 따라서 선택된 입력 해상도는 시각 정보의 품질과 사용 가능한 추론 용량 사이에서 균형을 유지해야 한다.

이미지 전처리(Image Preprocessing)는 카메라 데이터를 신경망 실행에 적합한 형태로 준비한다. 일반적인 작업에는 크기 조정(Resizing), 색상 변환(Color Conversion), 정규화(Normalization), 자르기(Cropping), 텐서 형식 변환(Tensor Formatting)이 포함된다. 이러한 작업은 모델 학습 과정에서 사용한 전처리 설정과 일치해야 한다. 색상 채널 순서, 정규화 값, 이미지 크기 조정이 잘못되면 CNN 모델 자체가 올바르게 배포되더라도 예측 정확도가 크게 저하될 수 있다.

학습된 CNN 모델은 일반적으로 개발 프레임워크에서 배포 호환 표현으로 내보낸다. PyTorch 모델은 ONNX로 내보낼 수 있으며, 이를 통해 연산 그래프와 학습된 파라미터를 호환되는 추론 환경으로 이전할 수 있다. 이후 ONNX Runtime 또는 NVIDIA TensorRT를 사용하여 선택된 엣지 플랫폼에서 모델을 실행할 수 있다. 학습과 추론을 분리하면 배포가 단순해지고 기존 학습 워크플로를 변경하지 않으면서 모델을 최적화할 수 있다.

TensorRT 최적화는 하드웨어에 효율적인 커널을 선택하고 호환되는 연산을 융합하며 메모리를 재사용하고 낮은 수치 정밀도를 적용하여 추론 성능을 향상할 수 있다. FP16 추론은 호환되는 NVIDIA GPU에서 특히 유용하다. 메모리 요구량을 줄이고 연산 처리량을 증가시킬 수 있기 때문이다. INT8 양자화(INT8 Quantization)는 적절한 보정 또는 양자화 인식 학습(Quantization-Aware Training)을 수행하고 대상 하드웨어가 효율적인 정수 연산을 지원한다면 추가적인 효율성 향상을 제공할 수 있다.

배포 과정에서는 원본 모델과 최적화된 모델 사이의 수치적 일관성을 유지해야 한다. 모델을 ONNX로 내보낸 후 원본 PyTorch 구현과 예측 결과를 비교해야 한다. 이후 최적화된 TensorRT 엔진도 동일한 입력 이미지를 사용하여 평가해야 한다. 작은 수치적 차이는 허용될 수 있지만, 탐지 신뢰도, 분류 결과, 위치 추정 정확도에 상당한 변화가 발생하면 추가적인 조사가 필요하다.

모델 정확도는 엣지 배포 품질을 결정하는 여러 요소 중 하나일 뿐이다. 실제 생산 시스템은 추론 지연 시간, 처리량, 메모리 소비, 에너지 효율성, 운영 신뢰성 요구사항도 충족해야 한다. 검증 정확도가 우수한 모델이라도 입력 이미지를 충분히 빠르게 처리하지 못하면 적합하지 않을 수 있다. 반대로 매우 빠른 모델이라도 대상 응용 분야에서 요구하는 탐지 정확도가 부족하면 사용할 수 없다.

추론 지연 시간(Inference Latency)은 개별 입력을 처리하고 예측 결과를 생성하는 데 필요한 시간을 의미한다. 컨베이어 검사 시스템에서 지연 시간은 시스템이 물체를 얼마나 빠르게 식별하고 후속 설비에 결과를 전달할 수 있는지를 결정한다. 컨베이어가 지속적으로 움직이는 경우 전체 처리 지연은 검사와 제품 처리를 수행할 수 있는 가용 시간 범위 내에 유지되어야 한다.

처리량(Throughput)은 특정 시간 동안 처리할 수 있는 입력의 수를 의미한다. 일반적으로 초당 프레임 수(Frames Per Second, FPS) 또는 초당 이미지 수(Images Per Second)로 측정한다. 여러 카메라 스트림을 처리하는 시스템은 활성화된 모든 카메라의 통합 처리량 요구사항을 충족해야 한다. 특히 대규모 배치나 대기열 기반 처리를 사용하는 경우 높은 처리량이 개별 응답의 낮은 지연 시간을 반드시 보장하지는 않는다.

종단 간 지연 시간(End-to-End Latency)은 전체 응용 파이프라인을 기준으로 측정해야 한다. 관련 처리 단계에는 이미지 획득, 데이터 전송, 전처리, 신경망 추론, 후처리, 통신, 출력 처리가 포함된다. CNN 실행 시간만 최적화하면 이미지 전송이나 후처리가 주요 병목으로 남아 있을 때 전체 시스템의 성능이 크게 개선되지 않을 수 있다.

메모리 관리는 임베디드 배포에서 또 다른 중요한 고려사항이다. 엣지 장치는 CPU, GPU, 운영체제, 응용 프로그램 프로세스가 물리적 메모리를 공유하는 경우가 많다. 모델 파라미터, 활성화 텐서, 카메라 버퍼, 전처리 데이터, 추론 컨텍스트가 모두 메모리를 소비한다. 여러 카메라 스트림이 동시에 작동하면 메모리 요구량이 크게 증가할 수 있으므로 신중한 버퍼 할당과 메모리 재사용이 필수적이다.

전력 소비는 엣지 시스템의 운영 비용과 열적 안정성에 영향을 미친다. 임베디드 컴퓨터는 산업용 제어함, 이동형 로봇, 소형 인클로저 내부에서 지속적으로 작동할 수 있으며, 이러한 환경에서는 냉각 용량이 제한적일 수 있다. 높은 연산 활용률은 온도를 상승시키고 열 스로틀링(Thermal Throttling)을 유발하여 지속적인 추론 성능을 저하시킬 수 있다. 따라서 배포 테스트에는 현실적인 주변 온도와 냉각 조건에서의 장시간 작동이 포함되어야 한다.

열 관리는 하드웨어 선택과 시스템 통합 과정에서 모두 고려해야 한다. 저전력 장치에는 수동 냉각(Passive Cooling)만으로 충분할 수 있지만, 고성능 플랫폼에는 능동 냉각(Active Cooling)이나 신중하게 설계된 공기 흐름이 필요할 수 있다. 엣지 컴퓨터의 물리적 설치 위치, 환기 경로, 먼지 보호, 인클로저 내부 온도는 모두 지속적인 성능에 영향을 미친다. 짧은 벤치마크 측정만으로는 장기적인 운영 동작을 신뢰성 있게 평가할 수 없다.

엣지 AI 배포에서는 소프트웨어 의존성도 신중하게 관리해야 한다. 운영체제 버전, GPU 드라이버, CUDA 버전, 추론 라이브러리, 모델 형식, 응용 프로그램 의존성은 서로 호환되어야 한다. 개발 환경에서 정상적으로 실행되는 모델이라도 소프트웨어 버전 차이나 지원되지 않는 연산자 때문에 배포 이후 실행되지 않을 수 있다. 재현 가능한 소프트웨어 환경을 구축하면 이러한 위험을 줄일 수 있다.

컨테이너화(Containerization)는 배포 환경을 표준화하는 데 도움을 줄 수 있다. Docker 컨테이너는 응용 프로그램과 의존성을 함께 패키징하여 개발 시스템과 운영 시스템 사이의 불일치를 줄인다. 그러나 GPU 접근, 장치 권한, 드라이버 호환성, 하드웨어 인터페이스는 여전히 올바르게 설정해야 한다. 컨테이너는 응용 프로그램 관리를 단순화하지만 플랫폼별 검증의 필요성을 없애지는 않는다.

로보틱스 응용 분야에서 엣지 AI 모델은 ROS 2(Robot Operating System 2)에 통합되는 경우가 많다. ROS 2는 토픽(Topics), 서비스(Services), 액션(Actions)을 통한 통신 메커니즘을 제공하여 지각 노드가 다른 로봇 구성 요소와 정보를 교환할 수 있도록 한다. 카메라 노드는 이미지를 발행하고, 추론 노드는 객체 탐지 결과를 생성하며, 내비게이션 또는 조작 노드는 생성된 정보를 활용할 수 있다.

일반적인 ROS 2 지각 파이프라인은 센서 획득, 전처리, 추론, 후처리를 관리하기 쉬운 소프트웨어 구성 요소로 분리한다. 이러한 모듈형 아키텍처(Modular Architecture)는 유지보수성을 높이고 개별 구성 요소를 독립적으로 최적화할 수 있도록 한다. 그러나 메시지 직렬화(Message Serialization), 전송 오버헤드(Transport Overhead), 대기열 관리(Queue Management), 동기화는 전체 지연 시간에 영향을 미칠 수 있다. 따라서 불필요한 데이터 복사를 최소화하고 처리 결과가 올바른 센서 타임스탬프와 일치하도록 파이프라인을 설계해야 한다.

여러 카메라 또는 서로 다른 유형의 센서를 사용하는 경우 센서 동기화(Sensor Synchronization)가 특히 중요하다. 로봇은 RGB 이미지, 깊이 측정값(Depth Measurements), LiDAR 관측 정보, 관성 데이터를 결합할 수 있다. 이러한 관측 정보가 적절하게 동기화되지 않으면 지각 시스템이 서로 다른 시점의 정보를 잘못 연결할 수 있다. 이러한 불일치는 위치 추정 정확도, 객체 추적 안정성, 환경 이해 능력을 저하시킬 수 있다.

엣지 AI 시스템은 즉각적인 추론과 중앙 집중식 학습(Centralized Learning)도 구분해야 한다. 엣지 장치는 일반적으로 학습된 모델을 실행하여 로컬 예측을 생성하고, 클라우드 또는 온프레미스 서버는 대규모 학습과 모델 업데이트를 관리한다. 이러한 분리를 통해 로봇이나 산업 장치가 모든 추론 요청을 전송할 필요 없이 연산 집약적인 학습을 강력한 인프라에서 수행할 수 있다.

모델 업데이트는 통제된 배포 프로세스를 따라야 한다. 새롭게 학습된 모델은 대표적인 데이터셋을 사용하여 평가하고 기존 운영 모델과 비교 검증한 다음 대상 엣지 하드웨어에 맞게 최적화해야 한다. 성공적인 테스트가 완료된 이후에만 실제 운영 장치에 배포해야 한다. 버전 관리를 통해 각 장치에서 실행 중인 모델을 식별하고 예상하지 못한 성능 저하가 발생하면 이전 버전으로 복구할 수 있다.

다수의 엣지 장치가 서로 다른 위치에 배포되면 플릿 관리(Fleet Management)가 중요해진다. 각 장치는 서로 다른 하드웨어 구성, 소프트웨어 버전, 센서 배치, 환경 조건을 가질 수 있다. 중앙 집중식 모니터링을 통해 모델 버전, 추론 지연 시간, 하드웨어 활용률, 오류율, 운영 상태를 수집할 수 있다. 이러한 정보는 유지보수나 소프트웨어 업데이트가 필요한 장치를 식별하는 데 도움을 준다.

네트워크 연결은 기본적인 엣지 추론을 위한 절대적인 필수 조건이 아니라 추가적인 기능으로 취급해야 한다. 견고한 엣지 응용 프로그램은 클라우드 연결이 일시적으로 중단되더라도 필수적인 로컬 지각 기능을 계속 수행할 수 있어야 한다. 연결이 복구되면 장치는 로그를 동기화하고, 선택된 데이터를 업로드하며, 모델 업데이트를 수신하고, 중앙 서비스와 운영 정보를 교환할 수 있다.

데이터 관리와 개인정보 보호(Data Privacy)도 엣지 AI 배포의 중요한 요소이다. 이미지를 로컬에서 처리하면 민감한 시각 정보를 외부 서버로 전송할 필요성을 줄일 수 있다. 시스템은 전체 이미지 스트림을 지속적으로 전송하는 대신 선택된 메타데이터, 탐지 결과, 익명화된 샘플을 저장할 수 있다. 데이터 보존 정책(Data Retention Policies)은 운영, 보안, 규제 요구사항에 따라 설계해야 한다.

실제 생산 환경에 배포하는 시스템에는 모니터링과 장애 감지(Fault Detection) 메커니즘이 포함되어야 한다. 시스템은 카메라 가용성, 이미지 획득 속도, 추론 지연 시간, 메모리 활용률, GPU 온도, 통신 상태를 모니터링해야 한다. 비정상적인 조건이 발생하면 적절한 경고를 생성하거나 사전에 정의된 복구 절차를 실행해야 한다. 모니터링은 운영 동작에 대한 가시성을 제공하고 작은 기술적 문제가 생산 중단으로 발전하는 것을 방지하는 데 도움을 준다.

산업 자동화와 자율 로보틱스에서는 신뢰성 요구사항(Reliability Requirements)이 특히 중요하다. 엣지 장치는 유효하지 않은 이미지, 일시적인 센서 중단, 추론 실패, 통신 오류를 처리하면서 통제되지 않은 시스템 동작을 유발하지 않아야 한다. 지각 결과를 사용할 수 없거나 신뢰도 수준이 충분하지 않을 때 응용 프로그램은 안전한 대체 동작(Safe Fallback Behavior)을 정의해야 한다. 안전과 관련된 의사결정이 단일 CNN 예측에만 의존해서는 안 된다.

모델 신뢰도(Model Confidence)는 배포 과정에서 신중하게 해석해야 한다. 객체 탐지의 신뢰도 점수는 반드시 실제 정답 확률로 보정된 값은 아니다. 시스템은 실제 운영 동작을 수행하기 전에 신뢰도 임계값(Confidence Thresholds), 시간적 일관성 검사(Temporal Consistency Checks), 다중 센서 확인(Multi-Sensor Confirmation), 규칙 기반 검증(Rule-Based Validation)을 필요로 할 수 있다. 이는 탐지 결과가 물리적 이동, 제품 불량 판정, 기계 작동을 유발할 수 있는 경우 특히 중요하다.

효과적인 엣지 AI 사례 연구(Edge AI Case Study)는 동일한 조건에서 여러 모델과 하드웨어 구성을 비교해야 한다. 후보 모델에는 기존 CNN, MobileNet과 같은 경량 아키텍처, 최적화된 객체 탐지 네트워크가 포함될 수 있다. 각 구성은 동일한 입력 해상도, 데이터셋, 전처리 파이프라인, 측정 절차를 사용하여 평가해야 한다. 이를 통해 정확도, 지연 시간, 처리량, 자원 소비 사이에서 가장 적절한 균형을 찾을 수 있다.

비교 과정에는 서로 다른 최적화 기법도 포함해야 한다. 깊이별 분리 합성곱(Depthwise Separable Convolution)은 합성곱 연산량을 줄이고, 가지치기(Pruning)는 불필요한 파라미터를 제거하며, FP16 또는 INT8 양자화(Quantization)는 수치 정보를 저장하는 데 필요한 정밀도를 낮출 수 있다. 이후 ONNX와 TensorRT를 사용하여 표준화된 모델 변환과 하드웨어별 추론 최적화를 수행할 수 있다. 이러한 방법을 결합하면 상당한 효율성 향상을 얻을 수 있지만, 각 단계는 독립적으로 검증해야 한다.

예를 들어 산업용 검사 시스템은 임베디드 GPU에서 실행되는 FP32 CNN 모델로 시작할 수 있다. 원본 모델은 정확도와 지연 시간을 비교하기 위한 기준을 제공한다. ONNX 내보내기와 TensorRT 최적화를 수행한 후 FP16 실행을 평가할 수 있다. 추가적인 효율성이 필요하다면 대표적인 보정 이미지를 사용하여 INT8 양자화를 테스트할 수 있다. 최종 구성은 개별 벤치마크 결과가 아니라 전체 파이프라인의 성능을 기준으로 선택해야 한다.

동일한 방법론은 모바일 로봇에도 적용할 수 있다. 여러 카메라를 장착한 로봇은 위치 추정과 내비게이션을 동시에 수행하면서 객체 탐지, 분류, 추적, 의미론적 환경 이해(Semantic Understanding)를 수행해야 할 수 있다. 하나의 대규모 모델은 지나치게 많은 연산 용량을 소비할 수 있다. 여러 개의 특화된 경량 모델을 사용하면 처리 요구사항을 더 효율적으로 분산할 수 있지만, 이들의 통합 자원 소비량은 사용 가능한 하드웨어 예산 이내에 있어야 한다.

물리적 AI(Physical AI) 시스템에서 엣지 AI는 단순히 클라우드 통신 비용을 줄이는 방법이 아니다. 엣지 AI는 디지털 지능과 물리적 작동을 연결하는 근본적인 아키텍처 계층이다. 엣지 컴퓨팅 플랫폼은 물리적 환경에서 관측 정보를 수신하고 이를 기계가 처리할 수 있는 표현으로 변환한 다음 계획 및 제어 시스템에 정보를 제공한다. 이러한 로컬 지능은 변화하는 환경과 신속하게 상호작용할 수 있도록 지원한다.

엣지, 온프레미스, 클라우드 컴퓨팅 사이의 관계는 계층형 아키텍처(Hierarchical Architecture)로 구성할 수 있다. 엣지 장치는 즉각적인 지각과 로컬 의사결정 지원을 수행한다. 온프레미스 인프라는 여러 장치를 조정하고 센서 정보를 통합하며 사이트 수준의 모델을 관리하고 플릿 지능(Fleet Intelligence)을 지원할 수 있다. 클라우드 인프라는 대규모 학습, 파운데이션 모델(Foundation Models), 중앙 집중식 분석, 장기적인 지식 관리를 제공할 수 있다. 이러한 분업 구조를 통해 각 컴퓨팅 계층은 자신이 보유한 자원과 운영 책임에 적합한 작업을 수행할 수 있다.

궁극적으로 성공적인 엣지 AI 배포를 위해서는 효율적인 CNN 아키텍처, 최적화된 추론 엔진, 적절한 임베디드 하드웨어, 신뢰할 수 있는 센서 파이프라인, 견고한 응용 소프트웨어의 통합이 필요하다. 모델 압축만으로 성공적인 운영을 보장할 수 없으며, 고성능 하드웨어만으로 잘못 설계된 데이터 파이프라인이나 불충분한 시스템 검증을 보완할 수도 없다. 완전한 배포 전략은 현실적인 운영 조건에서 정확도, 지연 시간, 처리량, 메모리, 전력, 열적 안정성, 연결성, 신뢰성을 종합적으로 평가해야 한다. 이러한 요소를 함께 설계하면 엣지 AI는 물리적 세계에서 지속적이고 지능적으로 작동해야 하는 산업용 컴퓨터 비전, 자율 로보틱스, 물리적 AI 시스템을 구현하기 위한 실용적인 기반이 된다.
