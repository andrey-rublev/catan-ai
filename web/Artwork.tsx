import type { XY } from './types'

const hex =
  'M-4-60Q0-62 4-60L50-33Q54-31 54-26V26Q54 31 50 33L4 60Q0 62-4 60L-50 33Q-54 31-54 26V-26Q-54-31-50-33Z'
const field = ['#5f9c65', '#e78e57', '#a6cd67', '#f9cf62', '#91acbd', '#f4d799']
const shade = ['#387456', '#b85a39', '#76ae55', '#eba23e', '#658099', '#e8b56b']
const grove: XY[] = [
  [-40, -12],
  [-27, -24],
  [-7, -36],
  [11, -27],
  [29, -20],
  [43, -6],
  [-46, 7],
  [-31, 10],
  [30, 9],
  [44, 21],
  [-20, 31],
  [15, 38],
  [30, 27],
  [0, 46],
  [-37, 25],
]
const crops: XY[] = [
  [-39, 4],
  [-31, 1],
  [-23, 2],
  [37, 1],
  [29, 6],
  [45, 9],
  [-30, 32],
  [-22, 29],
  [-12, 35],
  [11, 40],
  [20, 38],
  [28, 32],
  [4, 45],
  [-3, 42],
]
function Scene({ r }: { r: number }) {
  switch (r) {
    case 0:
      return (
        <>
          {grove.map(([x, y], i) => (
            <use key={i} href="#pine" transform={`translate(${x} ${y}) scale(${0.7 + (i % 4) / 6})`} />
          ))}
        </>
      )
    case 1:
      return (
        <>
          <path fill="#b75538" d="M-61 9-35-17-28-39-5-42 18-8 34-24 47-19 54 0 60 60H-60Z" />
          <path
            fill="#fcbb79"
            d="M-61 9-35-17-28-39-5-42-19-35-24-12-49 9ZM12 8 34-24 47-19 34-17 27 2Z"
          />
          {[-50, -17, 20].map((x, i) => (
            <g key={x} transform={`translate(${x} ${i === 1 ? 26 : 11})`}>
              <path fill="#9e4634" d="m-10 34 10-34 24-4 15 38Z" />
              <path fill="#df7348" d="M-10 34 0 0 16 2 13 35Z" />
              <path fill="#ffbe78" d="M0 0 10-6 24-4 16 2Z" />
              <path stroke="#ff9959" strokeWidth="3" d="M-3 13 15 15M-6 21 9 22" />
            </g>
          ))}
        </>
      )
    case 2:
      return (
        <>
          <path fill="#6ea451" d="M-60 14Q-20-20 55-21V60H-60Z" />
          <path fill="#c5df77" d="M-60-12Q0 0 55 38V68H-60Z" />
          <path fill="#88be55" d="M-60 32Q0 20 60 5V65H-60Z" />
          <path
            fill="none"
            stroke="#669a42"
            strokeWidth="2"
            d="m-30-23-3-6m2 6 3-9M0 41l-2-6m2 6 4-7M40 0l4-5"
          />
          <use href="#sheep" x="-35" y="9" />
          <use href="#sheep" x="19" y="27" />
          <use href="#sheep" transform="translate(32 -19) scale(-.72 .72)" />
          <path
            stroke="#fff8ce"
            strokeWidth="3"
            strokeLinecap="round"
            d="M-19 29h.5m6 3h.5m-4-9h.5M33 9h.5m6 4h.5M-4-40h.5"
          />
        </>
      )
    case 3:
      return (
        <>
          <path fill="#e7a433" d="M-55-20Q-5-39 55-21V70H-55Z" />
          {Array.from({ length: 15 }, (_, i) => (
            <path
              key={i}
              fill="none"
              stroke="#ffd966"
              strokeWidth="5"
              d={`M0-27Q${i * 11 - 77} -10 ${i * 22 - 154} 68`}
            />
          ))}
          {crops.map(([x, y], i) => (
            <use href="#grain" key={i} transform={`translate(${x} ${y}) rotate(${i % 2 ? 10 : -9})`} />
          ))}
        </>
      )
    case 4:
      return (
        <>
          {[
            [-32, -29],
            [5, -48],
            [33, -25],
            [-36, -5],
            [26, 0],
            [-8, 10],
          ].map(([x, y], i) => (
            <g key={i} transform={`translate(${x} ${y})`}>
              <path fill="#506780" d="M-36 52 0 0 38 52Z" />
              <path fill="#9db2c4" d="M-36 52 0 0-10 51Z" />
              <path fill="#738da5" d="M0 0 15 52-11 52Z" />
              <path fill="#f4f6ec" d="M-16 23 0 0 18 25 5 18 1 22-6 16Z" />
            </g>
          ))}
        </>
      )
    default:
      return (
        <>
          <path fill="#d99c56" d="M-56 10Q-20 12 10-25L55 1V55H-55Z" />
          <path fill="#ffdf93" d="M-60 10Q-20 12 10-25Q-10 15-60 48M-54 40Q0 26 31 2L64 59H-50Z" />
          <path fill="#e8b16a" d="M31 2Q6 40-42 50L66 66Z" />
          <path stroke="#b57e4d" strokeWidth="3" d="M-31 8v-22M34-5v-17" />
          <path
            fill="#849855"
            d="M-47-7q3-20 17-9 10-10 16 5l-14-3 3 10-7-8-8 9 3-10ZM20-17q3-15 14-7 8-9 14 3l-13-1 6 10-9-7Z"
          />
        </>
      )
  }
}

export function Artwork() {
  return (
    <defs>
      <path id="hex" d={hex} />
      <clipPath id="inside">
        <use href="#hex" />
      </clipPath>
      <g id="pine">
        <ellipse rx="10" ry="3.5" fill="#154d43" opacity=".4" />
        <path fill="#71432a" d="M-2-6h4v8h-4z" />
        <path fill="#195644" d="M0-31-9-15h4l-7 12Q0 1 12-3L5-15h4Z" />
        <path fill="#36855a" d="M0-31-9-15h4l-7 12L0-2Z" />
        <path fill="#79b95e" d="M0-31-9-15-3-17Z" />
      </g>
      <g id="grain" stroke="#ac6225" strokeWidth="1.5" fill="#ffdf6b">
        <path d="M0 1v-20M0-7q-8-3-5-10 6 4 5 10m0-5q8-3 6-10-6 4-6 10M0-17q-5-6 0-12 5 5 0 12" />
      </g>
      <g id="sheep">
        <ellipse fill="#47773c" opacity=".5" rx="11" ry="3" cy="5" />
        <path stroke="#384749" strokeWidth="2.5" d="M-6 0v6M3 0v6" />
        <path fill="#fffcef" d="M-10-2Q-14-9-8-10q3-6 8-2 8-3 9 7Q10 3 1 3T-10-2" />
        <path fill="#3b4042" d="M4-7q1-5 8-3l3 2-3 1q0 8-6 6Z" />
      </g>
      {field.map((color, r) => (
        <g id={'land' + r} key={r}>
          <use href="#hex" fill={color} />
          <g clipPath="url(#inside)">
            <path fill={shade[r]} d="M-55-30Q-10-18 55 19V63H-55Z" />
            <Scene r={r} />
          </g>
          <use href="#hex" stroke="#fff2b8" opacity=".65" strokeWidth="2" fill="none" />
        </g>
      ))}
      <g id="cloud">
        <path
          fill="#7f9bab"
          d="M-36 33a18 18 0 0 1-13-28 20 20 0 0 1 8-32 23 23 0 0 1 35-18 23 23 0 0 1 36 13 20 20 0 0 1 17 30 19 19 0 0 1-13 34 24 24 0 0 1-36 11 23 23 0 0 1-34-10Z"
        />
        <path
          fill="#c3d3da"
          d="M-36 28a18 18 0 0 1-13-27 20 20 0 0 1 8-31 23 23 0 0 1 35-17 23 23 0 0 1 36 13 20 20 0 0 1 17 29 19 19 0 0 1-13 33 24 24 0 0 1-36 10 23 23 0 0 1-34-10Z"
        />
        <path
          stroke="#e6eff2"
          strokeWidth="5"
          strokeLinecap="round"
          fill="none"
          d="M-37-16a15 15 0 0 1 13-13M-15-34a17 17 0 0 1 23-1M-30 12a16 16 0 0 0 14 6M12 10a16 16 0 0 0 19-10"
        />
      </g>
      <g id="pawn">
        <path
          fill="#253346"
          stroke="#fff3d7"
          strokeWidth="2"
          d="M-16 22Q-17 16-12 14L-6-4A11 11 0 1 1 6-4L12 14Q17 16 16 22Z"
        />
        <path stroke="#718196" strokeWidth="3" strokeLinecap="round" d="M-6-15l2-3M-6 11l3-10" />
      </g>
    </defs>
  )
}
