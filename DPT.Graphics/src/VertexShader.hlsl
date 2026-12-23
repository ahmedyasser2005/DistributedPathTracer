struct VSOutput
{
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD;
};

VSOutput main(uint id : SV_VertexID)
{
    float2 positions[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    float2 uvs[3] = { float2(0, 1), float2(0, -1), float2(2, 1) };

    VSOutput output;
    output.position = float4(positions[id], 0, 1);
    output.uv = uvs[id];

    return output;
}
