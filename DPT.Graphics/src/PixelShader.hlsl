Texture2D<float4> imageTexture : register(t0);
SamplerState imageSampler : register(s0);

float4 main(float4 position : SV_POSITION, float2 uv : TEXCOORD) : SV_TARGET
{
    float3 color = imageTexture.Sample(imageSampler, uv).rgb;

    color = color / (1.0 + color);
    color = pow(saturate(color), 1.0 / 2.2);

    return float4(color, 1.0);
}
