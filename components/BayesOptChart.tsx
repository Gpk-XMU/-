
import React, { useEffect, useRef } from 'react';
import * as d3 from 'd3';

interface Point {
  x: number;
  y: number;
}

interface BayesOptChartProps {
  trueFunction: (x: number) => number;
  observedPoints: Point[];
  gpData: { x: number; mean: number; std: number }[];
  acquisitionData: { x: number; val: number }[];
  nextSamplingPoint: number | null;
  domain: [number, number];
  acqLabel: string; // Dynamic label for the bottom chart
}

const BayesOptChart: React.FC<BayesOptChartProps> = ({
  trueFunction,
  observedPoints,
  gpData,
  acquisitionData,
  nextSamplingPoint,
  domain,
  acqLabel,
}) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const wrapperRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!svgRef.current || !wrapperRef.current || gpData.length === 0) return;

    const width = wrapperRef.current.clientWidth;
    const mainHeight = 300;
    const gap = 40;
    const acqHeight = 150;
    const totalHeight = mainHeight + gap + acqHeight;
    const margin = { top: 20, right: 30, bottom: 20, left: 50 };

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove(); // Clear previous renders

    // --- Scales ---
    const xScale = d3.scaleLinear()
      .domain(domain)
      .range([margin.left, width - margin.right]);

    // Y Scale for Main Plot (GP)
    // Find min/max of true function and GP data to set dynamic range
    const allY = [
      ...gpData.map(d => d.mean + d.std * 2),
      ...gpData.map(d => d.mean - d.std * 2),
      ...observedPoints.map(d => d.y)
    ];
    const yMin = Math.min(-2, ...allY);
    const yMax = Math.max(4, ...allY);
    
    const yScaleMain = d3.scaleLinear()
      .domain([yMin - 0.5, yMax + 0.5])
      .range([mainHeight, margin.top]);

    // Y Scale for Acquisition Plot
    const acqMax = d3.max(acquisitionData, d => d.val) || 1;
    const acqMin = d3.min(acquisitionData, d => d.val) || 0;
    // Add some padding
    const acqPadding = (acqMax - acqMin) * 0.1 || 0.1;
    
    const yScaleAcq = d3.scaleLinear()
      .domain([acqMin - acqPadding, acqMax + acqPadding])
      .range([totalHeight - margin.bottom, mainHeight + gap]);

    // --- Draw Axes ---
    const xAxisMain = d3.axisBottom(xScale).ticks(10);
    const yAxisMain = d3.axisLeft(yScaleMain);
    const xAxisAcq = d3.axisBottom(xScale).ticks(10);
    const yAxisAcq = d3.axisLeft(yScaleAcq).ticks(3);

    // Main Plot Axes
    svg.append("g")
      .attr("transform", `translate(0, ${mainHeight})`)
      .call(xAxisMain);
    svg.append("g")
      .attr("transform", `translate(${margin.left}, 0)`)
      .call(yAxisMain);

    // Acquisition Plot Axes
    svg.append("g")
      .attr("transform", `translate(0, ${totalHeight - margin.bottom})`)
      .call(xAxisAcq);
    svg.append("g")
      .attr("transform", `translate(${margin.left}, 0)`)
      .call(yAxisAcq);

    // Axis Labels
    svg.append("text")
      .attr("x", width / 2)
      .attr("y", margin.top / 2)
      .attr("text-anchor", "middle")
      .attr("fill", "#374151")
      .attr("font-weight", "bold")
      .text("目标函数与代理模型 (高斯过程)");

    svg.append("text")
      .attr("x", width / 2)
      .attr("y", mainHeight + gap / 2 + 12)
      .attr("text-anchor", "middle")
      .attr("fill", "#374151")
      .attr("font-weight", "bold")
      .text(`采集函数 (${acqLabel})`);

    // --- 1. Draw True Function (Faint Dotted Line) ---
    // Generate points for true function
    const trueLineData = d3.range(domain[0], domain[1], 0.05).map(x => ({ x, y: trueFunction(x) }));
    
    const lineTrue = d3.line<{x: number, y: number}>()
      .x(d => xScale(d.x))
      .y(d => yScaleMain(d.y))
      .curve(d3.curveMonotoneX);

    svg.append("path")
      .datum(trueLineData)
      .attr("fill", "none")
      .attr("stroke", "#9CA3AF")
      .attr("stroke-width", 2)
      .attr("stroke-dasharray", "5,5")
      .attr("d", lineTrue)
      .attr("opacity", 0.6);

    // --- 2. Draw Confidence Interval (Area) ---
    const area = d3.area<{x: number, mean: number, std: number}>()
      .x(d => xScale(d.x))
      .y0(d => yScaleMain(d.mean - 1.96 * d.std)) // 95% confidence
      .y1(d => yScaleMain(d.mean + 1.96 * d.std))
      .curve(d3.curveMonotoneX);

    svg.append("path")
      .datum(gpData)
      .attr("fill", "rgba(59, 130, 246, 0.2)") // Blue-500 with opacity
      .attr("d", area);

    // --- 3. Draw GP Mean Prediction (Solid Line) ---
    const lineMean = d3.line<{x: number, mean: number}>()
      .x(d => xScale(d.x))
      .y(d => yScaleMain(d.mean))
      .curve(d3.curveMonotoneX);

    svg.append("path")
      .datum(gpData)
      .attr("fill", "none")
      .attr("stroke", "#2563EB") // Blue-600
      .attr("stroke-width", 2)
      .attr("d", lineMean);

    // --- 4. Draw Observed Points ---
    svg.selectAll(".obs-point")
      .data(observedPoints)
      .enter()
      .append("circle")
      .attr("class", "obs-point")
      .attr("cx", d => xScale(d.x))
      .attr("cy", d => yScaleMain(d.y))
      .attr("r", 5)
      .attr("fill", "black")
      .attr("stroke", "white")
      .attr("stroke-width", 1.5);

    // --- 5. Draw Acquisition Function ---
    const lineAcq = d3.line<{x: number, val: number}>()
      .x(d => xScale(d.x))
      .y(d => yScaleAcq(d.val))
      .curve(d3.curveMonotoneX);

    // Fill area for Acquisition
    const areaAcq = d3.area<{x: number, val: number}>()
      .x(d => xScale(d.x))
      .y0(totalHeight - margin.bottom)
      .y1(d => yScaleAcq(d.val))
      .curve(d3.curveMonotoneX);

    svg.append("path")
      .datum(acquisitionData)
      .attr("fill", "rgba(16, 185, 129, 0.2)") // Emerald-500
      .attr("d", areaAcq);

    svg.append("path")
      .datum(acquisitionData)
      .attr("fill", "none")
      .attr("stroke", "#059669") // Emerald-600
      .attr("stroke-width", 2)
      .attr("d", lineAcq);

    // --- 6. Highlight Next Sampling Point ---
    if (nextSamplingPoint !== null) {
      const nextX = nextSamplingPoint;
      // Find closest value in data for Y position
      const closestAcq = acquisitionData.reduce((prev, curr) => 
        Math.abs(curr.x - nextX) < Math.abs(prev.x - nextX) ? curr : prev
      );
      const acqVal = closestAcq ? closestAcq.val : 0;

      // Vertical line from Acq to top
      svg.append("line")
        .attr("x1", xScale(nextX))
        .attr("x2", xScale(nextX))
        .attr("y1", totalHeight - margin.bottom)
        .attr("y2", margin.top)
        .attr("stroke", "#EF4444") // Red-500
        .attr("stroke-width", 1.5)
        .attr("stroke-dasharray", "4,2");

      // Point on Acquisition curve
      svg.append("circle")
        .attr("cx", xScale(nextX))
        .attr("cy", yScaleAcq(acqVal))
        .attr("r", 6)
        .attr("fill", "#EF4444");
        
      // Label
      svg.append("text")
        .attr("x", xScale(nextX) + 5)
        .attr("y", yScaleAcq(acqVal) - 10)
        .attr("fill", "#EF4444")
        .attr("font-size", "12px")
        .attr("font-weight", "bold")
        .text("下次采样");
    }

  }, [trueFunction, observedPoints, gpData, acquisitionData, nextSamplingPoint, domain, acqLabel]);

  return (
    <div ref={wrapperRef} className="w-full h-full min-h-[500px]">
      <svg ref={svgRef} className="w-full h-full min-h-[500px]" style={{overflow: 'visible'}} />
    </div>
  );
};

export default BayesOptChart;
