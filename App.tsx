
import React, { useState, useMemo, useEffect, useCallback } from 'react';
import { predictGP } from './utils/gaussianProcess';
import { normCDF, normPDF } from './utils/statistics';
import BayesOptChart from './components/BayesOptChart';
import { Play, StepForward, RotateCcw, Info, BookOpen, X } from 'lucide-react';

// --- 1. Define the "Black Box" Objective Function ---
const TRUE_FUNCTION = (x: number) => {
  // f(x) = e^(-(x-2)^2) + e^(-(x-6)^2/2) + sin(x) * 0.2
  return Math.exp(-Math.pow(x - 2, 2)) + 1.5 * Math.exp(-Math.pow(x - 6.5, 2) / 2) + Math.sin(x * 2) * 0.1;
};

const DOMAIN: [number, number] = [0, 10];

type AcquisitionType = 'UCB' | 'EI' | 'PI';

const App: React.FC = () => {
  // State
  const [observedPoints, setObservedPoints] = useState<{ x: number; y: number }[]>([]);
  const [iteration, setIteration] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [bestY, setBestY] = useState<number | null>(null);
  
  // New State for Acquisition Function
  const [acqType, setAcqType] = useState<AcquisitionType>('UCB');
  const [explorationParam, setExplorationParam] = useState(2.0); // Shared state for kappa (UCB) or xi (EI/PI)
  const [isDetailModalOpen, setIsDetailModalOpen] = useState(false);

  // Adjust default parameter when switching types
  const handleAcqTypeChange = (type: AcquisitionType) => {
    setAcqType(type);
    if (type === 'UCB') {
      setExplorationParam(2.0);
    } else {
      setExplorationParam(0.05); // Standard default for EI/PI
    }
  };

  // Grid for plotting and optimization search
  const plotGrid = useMemo(() => {
    const points = [];
    const step = 0.1;
    for (let x = DOMAIN[0]; x <= DOMAIN[1]; x += step) {
      points.push(parseFloat(x.toFixed(2)));
    }
    return points;
  }, []);

  // --- 2. Run Gaussian Process ---
  const gpResult = useMemo(() => {
    const trainX = observedPoints.map(p => p.x);
    const trainY = observedPoints.map(p => p.y);
    
    const lengthScale = 1.2; 
    const noise = 0.001;

    return predictGP(trainX, trainY, plotGrid, lengthScale, noise);
  }, [observedPoints, plotGrid]);

  // --- 3. Calculate Acquisition Function ---
  const acquisitionData = useMemo(() => {
    const data = [];
    const currentMax = bestY !== null ? bestY : -Infinity;

    for (let i = 0; i < plotGrid.length; i++) {
      const x = plotGrid[i];
      const mean = gpResult.means[i];
      const std = gpResult.stdDevs[i];
      let val = 0;

      if (acqType === 'UCB') {
        // UCB = mu + kappa * sigma
        val = mean + explorationParam * std;
      } else {
        // Prevent division by zero
        if (std === 0) {
            val = 0;
        } else {
            const xi = explorationParam;
            const z = (mean - currentMax - xi) / std;

            if (acqType === 'PI') {
                // PI = CDF(z)
                val = normCDF(z);
            } else if (acqType === 'EI') {
                // EI = (mu - best - xi) * CDF(z) + sigma * PDF(z)
                val = (mean - currentMax - xi) * normCDF(z) + std * normPDF(z);
            }
        }
      }

      data.push({ x, val, mean, std });
    }
    return data;
  }, [gpResult, acqType, explorationParam, plotGrid, bestY]);

  // --- 4. Determine Next Sampling Point ---
  const nextPoint = useMemo(() => {
    if (acquisitionData.length === 0) return null;
    
    // Find index of max value
    let maxIdx = 0;
    let maxVal = -Infinity;
    for(let i=0; i<acquisitionData.length; i++) {
        if(acquisitionData[i].val > maxVal) {
            maxVal = acquisitionData[i].val;
            maxIdx = i;
        }
    }
    return acquisitionData[maxIdx].x;
  }, [acquisitionData]);

  // --- Actions ---
  const samplePoint = useCallback((x: number) => {
    const y = TRUE_FUNCTION(x);
    setObservedPoints(prev => {
      const next = [...prev, { x, y }];
      const currentBest = next.reduce((max, p) => (p.y > max ? p.y : max), -Infinity);
      setBestY(currentBest);
      return next;
    });
    setIteration(prev => prev + 1);
  }, []);

  const handleStep = useCallback(() => {
    if (nextPoint !== null) {
        // Avoid sampling exactly same point
        const exists = observedPoints.some(p => Math.abs(p.x - nextPoint) < 0.05);
        if(exists) {
             setIsPlaying(false);
        } else {
            samplePoint(nextPoint);
        }
    }
  }, [nextPoint, observedPoints, samplePoint]);

  const handleReset = () => {
    setObservedPoints([]);
    setIteration(0);
    setBestY(null);
    setIsPlaying(false);
    const p1 = 1.0;
    const p2 = 8.0;
    samplePoint(p1);
    setTimeout(() => samplePoint(p2), 100);
  };

  useEffect(() => {
    if (observedPoints.length === 0) {
      handleReset();
    }
  }, []);

  useEffect(() => {
    let interval: any;
    if (isPlaying) {
      interval = setInterval(() => {
        handleStep();
        if (observedPoints.length > 20) {
          setIsPlaying(false);
        }
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [isPlaying, handleStep, observedPoints.length]);

  // Range configuration based on Acq Type
  const sliderConfig = useMemo(() => {
      if (acqType === 'UCB') return { min: 0, max: 10, step: 0.1, label: 'Kappa' };
      return { min: 0, max: 0.5, step: 0.01, label: 'Xi (ξ)' };
  }, [acqType]);

  return (
    <div className="min-h-screen flex flex-col bg-gray-50 font-sans text-gray-800 relative">
      
      {/* Header */}
      <header className="bg-white border-b border-gray-200 px-6 py-4 flex justify-between items-center">
        <div>
          <h1 className="text-2xl font-bold text-blue-700">贝叶斯优化演示 (Bayesian Optimization)</h1>
          <p className="text-sm text-gray-500">直观展示算法如何平衡探索 (Exploration) 与利用 (Exploitation)</p>
        </div>
        <div className="flex items-center gap-4">
            {/* Optional Links */}
        </div>
      </header>

      <main className="flex-1 p-4 md:p-8 flex flex-col lg:flex-row gap-6 max-w-7xl mx-auto w-full">
        
        {/* Sidebar Controls */}
        <div className="lg:w-1/4 flex flex-col gap-6">
          
          {/* Control Panel */}
          <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
            <h2 className="text-lg font-semibold mb-4 flex items-center gap-2">
              <Info className="w-5 h-5 text-blue-500" /> 控制面板
            </h2>

            {/* Acquisition Function Selector */}
            <div className="mb-5">
                <label className="block text-sm font-medium text-gray-700 mb-1">采集函数 (Acquisition Function)</label>
                <div className="grid grid-cols-3 gap-1 bg-gray-100 p-1 rounded-lg">
                    {(['UCB', 'EI', 'PI'] as AcquisitionType[]).map((type) => (
                        <button
                            key={type}
                            onClick={() => handleAcqTypeChange(type)}
                            className={`py-1.5 text-xs font-medium rounded-md transition-all ${
                                acqType === type 
                                ? 'bg-white text-blue-600 shadow-sm' 
                                : 'text-gray-500 hover:text-gray-700'
                            }`}
                        >
                            {type}
                        </button>
                    ))}
                </div>
            </div>

            <div className="flex flex-col gap-3 mb-6">
              <div className="flex gap-2">
                <button
                  onClick={() => setIsPlaying(!isPlaying)}
                  className={`flex-1 flex items-center justify-center gap-2 py-2 px-4 rounded-lg font-medium transition-colors ${
                    isPlaying 
                    ? 'bg-red-100 text-red-700 hover:bg-red-200' 
                    : 'bg-blue-600 text-white hover:bg-blue-700'
                  }`}
                >
                   {isPlaying ? '停止' : <><Play className="w-4 h-4" /> 自动运行</>}
                </button>

                <button
                  onClick={handleStep}
                  disabled={isPlaying}
                  className="flex-1 flex items-center justify-center gap-2 py-2 px-4 bg-gray-100 text-gray-700 rounded-lg hover:bg-gray-200 disabled:opacity-50 font-medium"
                >
                  <StepForward className="w-4 h-4" /> 单步执行
                </button>
              </div>
              
              <button
                onClick={handleReset}
                className="w-full flex items-center justify-center gap-2 py-2 px-4 border border-gray-300 text-gray-600 rounded-lg hover:bg-gray-50 text-sm"
              >
                <RotateCcw className="w-3 h-3" /> 重置 / 初始化
              </button>
            </div>

            {/* Hyperparameters */}
            <div className="mb-2">
              <div className="flex justify-between items-center mb-1">
                <label className="text-sm font-medium text-gray-700">{sliderConfig.label} (探索参数)</label>
                <span className="text-xs font-mono bg-gray-100 px-2 py-1 rounded">{explorationParam.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={sliderConfig.min}
                max={sliderConfig.max}
                step={sliderConfig.step}
                value={explorationParam}
                onChange={(e) => setExplorationParam(parseFloat(e.target.value))}
                className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
              />
              <p className="text-xs text-gray-500 mt-2">
                数值越大，算法越倾向于探索 (Exploration) 未知区域。<br/>
                数值越小，算法越倾向于开发 (Exploitation) 已知高值区域。
              </p>
            </div>
          </div>

          {/* Stats */}
          <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
            <h3 className="text-sm font-semibold text-gray-500 uppercase tracking-wider mb-4">统计数据</h3>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <p className="text-xs text-gray-400">迭代次数</p>
                <p className="text-xl font-bold text-gray-800">{iteration}</p>
              </div>
              <div>
                <p className="text-xs text-gray-400">当前最优值 Y</p>
                <p className="text-xl font-bold text-emerald-600">
                    {bestY ? bestY.toFixed(4) : '-'}
                </p>
              </div>
              <div>
                <p className="text-xs text-gray-400">采样点数</p>
                <p className="text-xl font-bold text-gray-800">{observedPoints.length}</p>
              </div>
            </div>
          </div>
        </div>

        {/* Main Chart Area */}
        <div className="lg:w-3/4 bg-white p-4 rounded-xl shadow-md border border-gray-100 flex flex-col relative z-0">
             <BayesOptChart 
                trueFunction={TRUE_FUNCTION}
                observedPoints={observedPoints}
                gpData={acquisitionData.map(d => ({ x: d.x, mean: d.mean, std: d.std }))}
                acquisitionData={acquisitionData.map(d => ({ x: d.x, val: d.val }))}
                nextSamplingPoint={nextPoint}
                domain={DOMAIN}
                acqLabel={acqType}
             />
             <div className="mt-4 p-4 bg-blue-50 rounded-lg border border-blue-100 text-sm text-blue-800 flex justify-between items-start">
                <div>
                    <p className="font-semibold mb-1">工作原理 ({acqType})：</p>
                    <p>
                        模型使用 <strong>{acqType === 'UCB' ? '置信上界 (UCB)' : acqType === 'EI' ? '期望提升 (EI)' : '提升概率 (PI)'}</strong> 策略来平衡探索与利用。
                        它综合考虑了预测均值和不确定性，计算出每个点的“潜在价值”，并选择价值最高的点作为下一次采样目标。
                    </p>
                </div>
                <button 
                    onClick={() => setIsDetailModalOpen(true)}
                    className="ml-4 flex-shrink-0 flex items-center gap-1 text-blue-700 hover:text-blue-900 font-semibold text-xs py-1 px-2 border border-blue-200 rounded bg-white hover:bg-blue-50 transition-colors"
                >
                    <BookOpen className="w-3 h-3" /> 详细原理
                </button>
             </div>
        </div>

      </main>

      {/* Detail Modal */}
      {isDetailModalOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50 backdrop-blur-sm">
              <div className="bg-white rounded-2xl shadow-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto flex flex-col">
                  <div className="flex justify-between items-center p-6 border-b border-gray-100 sticky top-0 bg-white z-10">
                      <h2 className="text-xl font-bold text-gray-800">采集函数详解 (Acquisition Functions)</h2>
                      <button 
                        onClick={() => setIsDetailModalOpen(false)}
                        className="p-2 rounded-full hover:bg-gray-100 text-gray-500 transition-colors"
                      >
                          <X className="w-5 h-5" />
                      </button>
                  </div>
                  
                  <div className="p-6 space-y-6 text-gray-700 leading-relaxed">
                      <section>
                          <h3 className="text-lg font-semibold text-blue-700 mb-2">什么是采集函数？</h3>
                          <p>
                              在贝叶斯优化中，我们无法直接知道目标函数的全貌，因此使用高斯过程（GP）作为代理模型。
                              采集函数是基于这个代理模型构建的辅助函数，用于量化在某个点进行采样的“价值”。
                              它帮助我们在 <strong>探索（Exploration，去不确定的地方）</strong> 和 <strong>利用（Exploitation，去已知好的地方）</strong> 之间做出决策。
                          </p>
                      </section>

                      <div className="grid gap-4 md:grid-cols-3">
                          <div className={`p-4 rounded-lg border ${acqType === 'UCB' ? 'bg-blue-50 border-blue-200 ring-1 ring-blue-300' : 'bg-gray-50 border-gray-200'}`}>
                              <h4 className="font-bold text-gray-900 mb-1">UCB (置信上界)</h4>
                              <p className="text-xs font-mono bg-white p-1 rounded border border-gray-200 mb-2 text-center">μ(x) + κ · σ(x)</p>
                              <p className="text-sm">
                                  最直观的方法。直接将预测均值加上标准差的倍数。Kappa (κ) 控制探索的激进程度。
                              </p>
                          </div>

                          <div className={`p-4 rounded-lg border ${acqType === 'EI' ? 'bg-blue-50 border-blue-200 ring-1 ring-blue-300' : 'bg-gray-50 border-gray-200'}`}>
                              <h4 className="font-bold text-gray-900 mb-1">EI (期望提升)</h4>
                              <p className="text-xs font-mono bg-white p-1 rounded border border-gray-200 mb-2 text-center">E[max(f(x) - f*, 0)]</p>
                              <p className="text-sm">
                                  计算在该点采样可能比当前最优值 (f*) 提升多少的期望值。通过参数 ξ 调节探索。
                              </p>
                          </div>

                          <div className={`p-4 rounded-lg border ${acqType === 'PI' ? 'bg-blue-50 border-blue-200 ring-1 ring-blue-300' : 'bg-gray-50 border-gray-200'}`}>
                              <h4 className="font-bold text-gray-900 mb-1">PI (提升概率)</h4>
                              <p className="text-xs font-mono bg-white p-1 rounded border border-gray-200 mb-2 text-center">P(f(x) > f*)</p>
                              <p className="text-sm">
                                  仅计算在该点采样能超过当前最优值的概率。容易陷入局部最优，通常不如 EI 常用。
                              </p>
                          </div>
                      </div>

                      <section>
                          <h3 className="text-lg font-semibold text-blue-700 mb-2">参数调节建议</h3>
                          <ul className="list-disc list-inside space-y-2">
                              <li><strong>Kappa (UCB)</strong>: 通常设为 2.0 到 5.0。值越大，越喜欢去不确定度高的地方。</li>
                              <li><strong>Xi (EI/PI)</strong>: 通常设为 0.01 到 0.1。用于给探索加一点“权重”，避免算法过于贪婪地只在最优值附近徘徊。</li>
                          </ul>
                      </section>
                  </div>
                  
                  <div className="p-6 border-t border-gray-100 bg-gray-50 rounded-b-2xl flex justify-end">
                      <button 
                          onClick={() => setIsDetailModalOpen(false)}
                          className="px-6 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 font-medium"
                      >
                          明白
                      </button>
                  </div>
              </div>
          </div>
      )}

    </div>
  );
};

export default App;
