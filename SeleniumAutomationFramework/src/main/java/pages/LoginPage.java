package pages;

import org.openqa.selenium.By;

import org.openqa.selenium.WebDriver;
import org.openqa.selenium.WebElement;
import org.openqa.selenium.interactions.Actions;

public class LoginPage {
    WebDriver driver;

    private By loginButton = By.name("proceed");
    private By forgotPasswordLink = By.linkText("Forgot password?");
    private By nextButton = By.name("next");
    private By privacyPolicyLink = By.linkText("Privacy Policy");

    public LoginPage(WebDriver driver) {
        this.driver = driver;
    }

    public void clickLogin() {
        driver.findElement(loginButton).click();
    }

    public void clickForgotPassword() {
        driver.findElement(forgotPasswordLink).click();
    }

    public void clickNext() {
        driver.findElement(nextButton).click();
    }

    public void clickPrivacyPolicy() {
        WebElement pp = driver.findElement(privacyPolicyLink);
        Actions actions = new Actions(driver);
        actions.moveToElement(pp).click().perform();
    }
}
