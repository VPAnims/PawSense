package com.example.doggyapp;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.media.ThumbnailUtils;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;

import com.example.doggyapp.ml.DoggModel;
import com.example.doggyapp.ml.Dog;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.support.common.FileUtil;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public class MainActivity extends AppCompatActivity {

    Button button;
    Button buttontwo;
    Button buttonthree;
    Button buttonfour;
    ImageView imageView;
    TextView text;
    TextView texty;

    Bitmap artImage = null;

    int img_size = 224;
    int yolo_img_size = 640;

    String emotion = "";
    String check = "";
    String finalemotion = "";

    Boolean Specific = false;

    float[][] art_keypoints;

    private Interpreter poseInterpreter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        buttonfour = findViewById(R.id.button2);
        buttonthree = findViewById(R.id.button4);
        button = findViewById(R.id.button);
        buttontwo = findViewById(R.id.button3);
        imageView = findViewById(R.id.imageView);
        text = findViewById(R.id.sample_text);
        texty = findViewById(R.id.text2);

        loadPoseModel();

        button.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View view) {
                buttonthree.setVisibility(View.VISIBLE);
                buttonfour.setVisibility(View.VISIBLE);
                buttontwo.setVisibility(View.INVISIBLE);
                button.setVisibility(View.INVISIBLE);
                if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    Intent cameraIntent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
                    startActivityForResult(cameraIntent, 3);
                } else {
                    requestPermissions(new String[]{Manifest.permission.CAMERA}, 100);
                }
            }
        });

        buttontwo.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View view) {
                buttonthree.setVisibility(View.VISIBLE);
                buttonfour.setVisibility(View.VISIBLE);
                buttontwo.setVisibility(View.INVISIBLE);
                button.setVisibility(View.INVISIBLE);
                text.setVisibility(View.VISIBLE);
                Intent cameraIntent = new Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI);
                startActivityForResult(cameraIntent, 1);
            }
        });
        buttonfour.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View view) {
                buttonthree.setVisibility(View.INVISIBLE);
                buttonfour.setVisibility(View.INVISIBLE);
                buttontwo.setVisibility(View.VISIBLE);
                button.setVisibility(View.VISIBLE);
                texty.setVisibility(View.INVISIBLE);
                text.setVisibility(View.INVISIBLE);
                imageView.setImageResource(R.drawable.logo);
            }
        });
        buttonthree.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View view) {
                if (artImage == null) {
                    text.setText("No image available — please capture or select one first.");
                    return;
                }
                if (art_keypoints == null) {
                    text.setText("No keypoints available — try a clearer dog image.");
                    return;
                }

                String explain = emotionExplanation(finalemotion);
                Bitmap annotate = drawEmotionOverlay(art_keypoints, finalemotion,
                        artImage
                );

                if (annotate != null) {
                    imageView.setImageBitmap(annotate);
                    texty.setVisibility(View.VISIBLE);
                    texty.setText(explain);
                } else {
                    text.setText("Failed to draw overlay — no valid keypoints found.");
                }
            }
        });
    }
    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        if (resultCode == RESULT_OK && data != null) {
            Bitmap image = null;

            if (requestCode == 3) {
                image = (Bitmap) data.getExtras().get("data");
                int dimension = Math.min(image.getWidth(), image.getHeight());
                image = ThumbnailUtils.extractThumbnail(image, dimension, dimension);
                imageView.setImageBitmap(image);
                artImage = image;
                Bitmap cnnInput = Bitmap.createScaledBitmap(image, img_size, img_size, false);
                check = identify(cnnInput);

                if (check.equals("other")) {
                    text.setText("This image doesn't show enough to get a clear result");
                } else if (check.equals("dog")) {
                    emotion = classifyImage(cnnInput);

                    Bitmap yoloInput = Bitmap.createScaledBitmap(image, yolo_img_size, yolo_img_size, false);
                    float[][] keypoints = runYOLO(yoloInput);
                    String refined = (keypoints != null) ? refineEmotion(emotion, keypoints) : emotion;

                    art_keypoints = keypoints;
                    text.setText(refined);
                    if(Specific == false){
                        texty.setVisibility(View.VISIBLE);
                        texty.setText("Take a more clear image to get a more specific result!");
                    }
                }

            } else if (requestCode == 1) {
                Uri dat = data.getData();
                try {
                    image = MediaStore.Images.Media.getBitmap(this.getContentResolver(), dat);
                } catch (IOException e) {
                    e.printStackTrace();
                }

                if (image != null) {
                    imageView.setImageBitmap(image);
                    artImage = image;
                    Bitmap cnnInput = Bitmap.createScaledBitmap(image, img_size, img_size, false);
                    check = identify(cnnInput);

                    if (check.equals("other")) {
                        text.setText("This image doesn't show enough to get a clear result");
                    } else if (check.equals("dog")) {
                        emotion = classifyImage(cnnInput);

                        Bitmap yoloInput = Bitmap.createScaledBitmap(image, yolo_img_size, yolo_img_size, false);
                        float[][] keypoints = runYOLO(yoloInput);
                        String refined = (keypoints != null) ? refineEmotion(emotion, keypoints) : emotion;

                        art_keypoints = keypoints;
                        text.setText(refined);
                        if(Specific == false){
                            texty.setVisibility(View.VISIBLE);
                            texty.setText("Take a more clear image to get a more specific result!");
                        }
                    }
                }
            }
        }
        super.onActivityResult(requestCode, resultCode, data);
    }


    private String identify(Bitmap image) {
        String output = "";
        try {
            Dog model = Dog.newInstance(getApplicationContext());

            Bitmap resized = Bitmap.createScaledBitmap(image, 224, 224, true);

            TensorBuffer inputFeature0 = TensorBuffer.createFixedSize(
                    new int[]{1, 224, 224, 3}, DataType.FLOAT32);

            ByteBuffer byteBuffer = ByteBuffer.allocateDirect(4 * 224 * 224 * 3);
            byteBuffer.order(ByteOrder.nativeOrder());

            int[] pixels = new int[224 * 224];
            resized.getPixels(pixels, 0, 224, 0, 0, 224, 224);

            for (int i = 0; i < pixels.length; i++) {
                int val = pixels[i];
                float r = ((val >> 16) & 0xFF) / 255.0f;
                float g = ((val >> 8) & 0xFF) / 255.0f;
                float b = (val & 0xFF) / 255.0f;
                byteBuffer.putFloat(r);
                byteBuffer.putFloat(g);
                byteBuffer.putFloat(b);
            }

            inputFeature0.loadBuffer(byteBuffer);

            Dog.Outputs outputs = model.process(inputFeature0);
            TensorBuffer outputFeature0 = outputs.getOutputFeature0AsTensorBuffer();
            float[] confidence = outputFeature0.getFloatArray();

            String[] classes = {"dog", "other"};

            int maxPos = 0;
            float maxConf = 0f;
            for (int i = 0; i < confidence.length; i++) {
                if (confidence[i] > maxConf) {
                    maxConf = confidence[i];
                    maxPos = i;
                }
            }

            output = classes[maxPos];
            Log.d("DogID", "Predicted: " + output + " (Conf: " + maxConf + ")");

            model.close();

        } catch (IOException e) {
            e.printStackTrace();
            text.setText("Dog ID model load failed");
        }

        return output;
    }

    private String classifyImage(Bitmap image) {
        String predClass = "";
        try {
            if (image.getWidth() != img_size || image.getHeight() != img_size) {
                text.setText("Error: Image must be " + img_size + "x" + img_size);
                return predClass;
            }

            DoggModel model = DoggModel.newInstance(getApplicationContext());

            TensorBuffer inputFeature0 = TensorBuffer.createFixedSize(new int[]{1, img_size, img_size, 3}, DataType.FLOAT32);
            ByteBuffer byteBuffer = ByteBuffer.allocateDirect(4 * img_size * img_size * 3);
            byteBuffer.order(ByteOrder.nativeOrder());

            int[] intValues = new int[img_size * img_size];
            image.getPixels(intValues, 0, image.getWidth(), 0, 0, image.getWidth(), image.getHeight());

            int pixel = 0;
            for (int i = 0; i < img_size; i++) {
                for (int j = 0; j < img_size; j++) {
                    int val = intValues[pixel++];
                    byteBuffer.putFloat((val >> 16) & 0xFF);
                    byteBuffer.putFloat((val >> 8) & 0xFF);
                    byteBuffer.putFloat(val & 0xFF);
                }
            }

            inputFeature0.loadBuffer(byteBuffer);
            DoggModel.Outputs outputs = model.process(inputFeature0);
            TensorBuffer outputFeature0 = outputs.getOutputFeature0AsTensorBuffer();
            float[] confidence = outputFeature0.getFloatArray();

            String[] classes = {"alert", "angry", "frown", "happy", "relax"};

            int maxPos = 0;
            float maxConf = 0f;
            for (int i = 0; i < confidence.length; i++) {
                if (confidence[i] > maxConf) {
                    maxConf = confidence[i];
                    maxPos = i;
                }
                Log.d("ModelOutput", classes[i] + ": " + confidence[i]);
            }

            predClass = classes[maxPos];
            model.close();

        } catch (IOException e) {
            e.printStackTrace();
            text.setText("Model load failed");
        } catch (Exception e) {
            e.printStackTrace();
            text.setText("Inference error: " + e.getMessage());
        }
        return predClass;
    }

    private float[][] runYOLO(Bitmap image) {
        if (poseInterpreter == null) return null;

        ByteBuffer byteBuffer = convertBitmapToByteBuffer(image);

        float[][][] output = new float[1][77][8400];
        poseInterpreter.run(byteBuffer, output);

        return extractKeypoints(output);
    }

    private float[][] extractKeypoints(float[][][] output) {
        if (output == null) return null;

        int numDetections = output[0][0].length;
        int numKeypoints = 24;
        float[][] keypoints = new float[numKeypoints][3];

        float maxScore = 0f;
        int bestIdx = -1;

        for (int i = 0; i < numDetections; i++) {
            float objConf = output[0][4][i];
            if (objConf > maxScore) {
                maxScore = objConf;
                bestIdx = i;
            }
        }

        if (bestIdx == -1) return null;

        int start = 5;
        for (int k = 0; k < numKeypoints; k++) {
            float x = output[0][start + k * 3][bestIdx];
            float y = output[0][start + k * 3 + 1][bestIdx];
            float conf = output[0][start + k * 3 + 2][bestIdx];

            keypoints[k][0] = x;
            keypoints[k][1] = y;
            keypoints[k][2] = conf;
        }

        return keypoints;
    }

    private ByteBuffer convertBitmapToByteBuffer(Bitmap bitmap) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();

        ByteBuffer byteBuffer = ByteBuffer.allocateDirect(4 * width * height * 3);
        byteBuffer.order(ByteOrder.nativeOrder());

        int[] intValues = new int[width * height];
        bitmap.getPixels(intValues, 0, width, 0, 0, width, height);

        int pixel = 0;
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                int val = intValues[pixel++];
                byteBuffer.putFloat(((val >> 16) & 0xFF) / 255.f);
                byteBuffer.putFloat(((val >> 8) & 0xFF) / 255.f);
                byteBuffer.putFloat((val & 0xFF) / 255.f);
            }
        }
        return byteBuffer;
    }

    private void loadPoseModel() {
        try {
            poseInterpreter = new Interpreter(FileUtil.loadMappedFile(this, "best_float32.tflite"));
            Log.d("YOLO", "Pose model loaded successfully");
        } catch (IOException e) {
            e.printStackTrace();
            text.setText("Pose model load failed");
        }
    }

    private String refineEmotion(String baseEmotion, float[][] keypoints) {
        if (keypoints == null || keypoints.length < 24) return baseEmotion;

        float head = keypoints[0][2];
        float body = keypoints[12][2];
        float tail = keypoints[23][2];
        float leftEar = keypoints[21][2];
        float rightEar = keypoints[22][2];
        float frontLeftPaw = keypoints[15][2];
        float frontRightPaw = keypoints[16][2];
        float backLeftPaw = keypoints[19][2];
        float backRightPaw = keypoints[20][2];

        if (baseEmotion.equals("happy")) {
            if (tail > 0.7 && leftEar > 0.5 && rightEar > 0.5) {
                Specific = true;
                finalemotion = "very_happy";
                return "Your dog is very happy!";
            }
            if (tail > 0.5 && head > 0.5) {
                Specific = true;
                finalemotion = "playful";
                return "Your dog is playful! ";
            }
            if (tail < 0.3 && body > 0.5) {
                Specific = true;
                finalemotion = "excited_but_nervous";
                return "Your dog is excited but nervous";
            }
            Specific = false;
            finalemotion = "happy";
            return "Your dog is happy!";
        }

        if (baseEmotion.equals("alert")) {
            if (head > 0.6 && body > 0.6){
                Specific = true;
                finalemotion = "curious";
                return "Your dog is curious!";

            }
            if (leftEar < 0.2 && rightEar < 0.2){
                Specific = true;
                finalemotion = "nervous";
                return "Your dog is nervous";
            }
            if (tail > 0.5 && (frontLeftPaw > 0.5 || frontRightPaw > 0.5)){
                Specific = true;
                finalemotion = "ready_to_play";
                return "Your dog is ready to play!";
            }
            Specific = false;
            finalemotion = "alert";
            return "Your dog is alert";
        }

        if (baseEmotion.equals("angry")) {
            if (tail < 0.2 && body < 0.4){
                Specific = true;
                finalemotion = "scared";
                return "Your dog is scared";
            }
            if (tail > 0.5 && head > 0.5){
                Specific = true;
                finalemotion = "dominant";
                return "Your dog is asserting dominance";
            }
            if (leftEar > 0.5 && rightEar > 0.5){
                Specific = true;
                finalemotion = "annoyed";
                return "Your dog is annoyed";
            }
            Specific = false;
            finalemotion = "angry";
            return "Your dog is angry";
        }

        if (baseEmotion.equals("frown")) {
            if (tail < 0.2 && leftEar < 0.2 && rightEar < 0.2){
                Specific = true;
                finalemotion = "sad";
                return "Your dog is sad";
            }
            if (head < 0.3 && body < 0.3){
                Specific = true;
                finalemotion = "tired";
                return "Your dog is tired";
            }
            if (tail < 0.3 && head < 0.3){
                Specific = true;
                finalemotion = "submissive";
                return "Your dog is being submissive";
            }
            Specific = false;
            finalemotion = "frown";
            return "Your dog is frowning";
        }

        if (baseEmotion.equals("relax")) {
            if (body < 0.3 && head < 0.3){
                Specific = true;
                finalemotion = "sleepy";
                return "Your dog is sleepy";
            }
            if (tail > 0.5 && body > 0.5){
                Specific = true;
                finalemotion = "content";
                return "Your dog is content";
            }
            if (backLeftPaw < 0.3 && backRightPaw < 0.3){
                Specific = true;
                finalemotion = "sleepy";
                return "Your dog is lying down, it might be sleepy";
            }

            Specific = false;
            return "Your dog is relaxed";
        }
        Specific = false;
        finalemotion = "relax";
        return baseEmotion;
    }
    private Bitmap drawEmotionOverlay(float[][] keypoints, String finalEmotion, Bitmap originalImage) {
        if (keypoints == null) return null;

        Bitmap overlay = originalImage.copy(Bitmap.Config.ARGB_8888, true);
        Canvas canvas = new Canvas(overlay);

        Paint pointPaint = new Paint();
        pointPaint.setColor(Specific ? Color.GREEN : Color.CYAN);
        pointPaint.setStyle(Paint.Style.FILL);
        pointPaint.setStrokeWidth(12f);
        pointPaint.setAntiAlias(true);

        Paint linePaint = new Paint();
        linePaint.setColor(Color.WHITE);
        linePaint.setStrokeWidth(5f);
        linePaint.setAntiAlias(true);

        int[] importantIndices = {0,12,23,21,22,15,16,19,20};
        int[][] connections = {{0,12},{12,23},{12,15},{12,16},{12,19},{12,20},{0,21},{0,22}};

        float[][] pixelKeypoints = new float[keypoints.length][3];
        for (int i = 0; i < keypoints.length; i++) {
            pixelKeypoints[i][0] = keypoints[i][0] * originalImage.getWidth();
            pixelKeypoints[i][1] = keypoints[i][1] * originalImage.getHeight();
            pixelKeypoints[i][2] = keypoints[i][2];
        }

        for (int[] pair : connections) {
            int i1 = pair[0], i2 = pair[1];
            if (i1 < pixelKeypoints.length && i2 < pixelKeypoints.length) {
                float x1 = pixelKeypoints[i1][0], y1 = pixelKeypoints[i1][1];
                float x2 = pixelKeypoints[i2][0], y2 = pixelKeypoints[i2][1];
                float c1 = pixelKeypoints[i1][2], c2 = pixelKeypoints[i2][2];
                if (c1 > 0.1f && c2 > 0.1f) canvas.drawLine(x1, y1, x2, y2, linePaint);
            }
        }

        for (int index : importantIndices) {
            if (index < pixelKeypoints.length) {
                float x = pixelKeypoints[index][0], y = pixelKeypoints[index][1];
                float conf = pixelKeypoints[index][2];
                if (conf > 0.1f) canvas.drawCircle(x, y, 10f, pointPaint);
            }
        }

        return overlay;
    }


    private String emotionExplanation(String emotion) {
        switch (emotion) {
            case "very_happy": return "Tail up and ears forward, your dog is very cheerful and confident.";
            case "playful": return "Tail wagging and head raised, your dog wants to play!";
            case "excited_but_nervous": return "Tail down but alert, excited yet cautious.";
            case "curious": return "Head and body raised, something has caught your dog’s interest.";
            case "nervous": return "Ears back, your dog is feeling uneasy.";
            case "ready_to_play": return "Tail up, paws ready, your dog is playful and energetic.";
            case "scared": return "Tail tucked, body low, your dog feels scared or threatened.";
            case "dominant": return "Tail high, head up, confident and asserting control.";
            case "annoyed": return "Ears forward, tense posture, your dog is irritated.";
            case "sad": return "Tail down, ears drooped, your dog is sad or disappointed.";
            case "tired": return "Head and body low, your dog is likely tired.";
            case "submissive": return "Tail and head lowered, showing submission.";
            case "sleepy": return "Body relaxed, head down, your dog is ready to nap.";
            case "content": return "Relaxed posture and tail calm, your dog feels safe and happy.";
            case "angry": return "General emotion detected from posture and facial cues.";
            case "frown": return "General emotion detected from posture and facial cues.";
            case "happy": return "General emotion detected from posture and facial cues.";
            case "relax": return "General emotion detected from posture and facial cues.";
            case "alert": return "General emotion detected from posture and facial cues.";
            default:return "General emotion detected from posture and facial cues.";
        }
    }
}
